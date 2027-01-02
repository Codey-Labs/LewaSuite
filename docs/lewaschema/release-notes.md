---
description: "LewaSchema 1.0.0 release notes: features, performance, checks, and notes."
---

# LewaSchema release notes

## Version 1.0.0

First release of LewaSchema.

Roblox Studio imports LewaSchema.rbxm with **Insert from File...**. Put the imported `LewaSchema` ModuleScript in `ReplicatedStorage`. In Luau projects with Roblox-style `require`, require the `src` folder as `path.to.LewaSchema`. In Lune, load `src` through `tests/harness.luau`.

## Added

- Chainable schema objects. Every chain method returns a new frozen schema and leaves the old schema unchanged.
- `:Validate(value)` returns `{ OK = true, Value }` or `{ OK = false, Issues }`. `:IsValid(value)` returns a boolean, stops at the first error, and makes no issue tables.
- Issue `Path`, `Code`, and `Message` values with nested Object fields, Array indexes, and Dictionary keys. `Code` is a unique symbol from `LewaSchema.Enums.Codes` (for example `LewaSchema.Enums.Codes.TooSmall`), not a string. `tostring(code)` returns `"LewaSchema.Codes."` plus the code name. All 19 issue codes are emitted by the documented checks. `LewaSchema.Enums` is a frozen static table with `Codes`.
- Common methods: `:nullable()`, `:default(value)`, `:refine(fn, message?)`, `:message(text)`, `:describe(text)`, `:Validate(value)`, and `:IsValid(value)`.
- Core and Luau types: `String`, `Number`, `Integer`, `Boolean`, `Any`, `Nil`, `Func`, `Thread`, `Literal`, `Choice`, `Buffer`, and `DataType`.
- String checks: `:min`, `:max`, `:length`, `:pattern`, `:startsWith`, `:endsWith`, `:contains`, `:ascii`, `:email`, `:url`, and `:uuid`.
- Number and Integer checks: `:min`, `:max`, `:gt`, `:lt`, `:between`, `:int`, `:positive`, `:negative`, `:multipleOf`, and `:coerce`.
- Boolean `:coerce()`. Buffer `:min`, `:max`, and `:length` in bytes.
- Table types: `Object`, `Array`, `Tuple`, `Dictionary`, `Union`, `Intersection`, and `Lazy`.
- Object modes: `:strict()`, `:strip()`, `:passthrough()`, and `:catchall(schema)`. Object chains: `:pick`, `:omit`, `:partial`, `:required`, `:extend`, `:merge`, `:version`, and `:upgrade`.
- Array checks: count bounds, `:unique()`, dense-list validation, and item transformations. Tuple `:rest(schema)` and nullable or default fixed items. Dictionary key and value checks with count bounds.
- Union branch order and `:discriminated(field)` tag branches. Intersection checks every schema and merges table outputs in order.
- Versioned Object data with ordered upgrades, `Version` output, `InvalidVersion`, `VersionTooNew`, and `UpgradeFailed` issues. Missing upgrade steps raise a schema error on first use.
- All 48 named Roblox schemas: 13 special-method types and 35 type-check schemas. Special methods: `Instance():isA`, `Instance():className`, `Vector2` and `Vector3` bounds, magnitude, and coercion, `DateTime` bounds and coercion, `NumberRange` and `NumberSequence` bounds, and `TweenInfo():time`. `DataType("Enums")` checks the global `Enum` root because `LewaSchema.Enums` is the static issue code table.
- `Collection()` accepts both `Collection` and the current engine `CollectionHandle` value type returned by `CollectionService:CreateCollection`.
- Compiled checks are built once on first use and reused by `:Validate` and `:IsValid`. The issue path builds no strings on success. Output tables are copied only when a default, strip, coercion, or upgrade changes the result. Inputs are never edited.
- Protected `:refine`, `:default`, and `:upgrade` functions turn raised errors into issues.
- Moonwave comments on public methods, `--!strict`, `--!optimize 2`, frozen schema and module tables, and core types that do not touch Roblox globals.
- Documentation pages in `docs/lewaschema/` and the `LewaSchema.rbxm` model built from `src`.

## Performance

Measured on January 1, 2027 with Lune 0.10.5+709 on macOS. The benchmark validates a nested order schema with objects, arrays, strings, numbers, patterns, defaults, and uniqueness over 100,000 checks.

| Check path | Total for 100,000 | Time per check | Checks per second |
| --- | --- | --- | --- |
| `:IsValid` | 1639.78 ms | 16.4 µs | 60,984 |
| `:Validate` | 2081.18 ms | 20.8 µs | 48,050 |
| Hand-written checks | 636.80 ms | 6.37 µs | 157,035 |

`:IsValid` took 2.58 times the hand-written time. `:Validate` took 3.27 times the hand-written time. This benchmark records the measured numbers only; it does not claim a speedup.

## Checks

- Lune: core 383 checks, tables 349 checks, examples 59 checks, performance 2 checks. All pass.
- Roblox Studio test: 477 checks, 477 passed. It covers all 19 symbol issue codes, all named Roblox types, special methods, coercion, `DataType`, and the Roblox example.
- `stylua --check LewaSchema/src LewaSchema/tests` passes.
- `LewaSchema.rbxm` is built from `default.project.json`.

## Notes

- `Secret()` valid-value testing needs a stored secret that `HttpService:GetSecret` can read. The Studio test checks its rejection path and accepts a valid `Secret` when one is available.
- Roblox `vector.create` returns a `Vector3`, so Roblox Studio cannot construct a value with `typeof == "vector"`. The Lune test covers `DataType("vector")` with a real Luau vector value; the Studio test covers matching and rejection.
- Not included: no `Set` type, no JSON null, no async checks, no transforms other than `:coerce()` and version upgrades, and no `:optional()` alias.
