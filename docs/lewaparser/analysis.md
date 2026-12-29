---
description: "Inspect Doc analysis methods for variables, globals, calls, requires, unused checks, and complexity."
---

# Analysis

Analysis methods read a parsed `Doc` and return findings. A Doc never changes, so each method stores its result on the Doc. Repeat calls return the same tables.

If you change the source, call `doc:Reparse(newSource)` and analyze the new Doc.

## Method overview

| Method | Returns |
| --- | --- |
| `Variables()` | Local variable records. Same table as `doc.variables`. |
| `TypeAnnotations(inferTypes?)` | Type annotation records in source order. |
| `Globals()` | Globals used in the file, with read and write counts. |
| `Functions()` | Function expression nodes in source order. |
| `Calls()` | Call expression nodes in source order. |
| `Requires()` | `require` records with raw text, path, and kind. |
| `UnusedVariables()` | Issues for locals, parameters, and local functions that are never read. |
| `Shadowing()` | Issues for locals that hide another local with the same name. |
| `Unreachable()` | Issues for statements after `return`, `break`, or `continue`. |
| `Audit()` | Combined unused, shadowing, and unreachable issues, sorted by location. |
| `Complexity()` | Size and complexity counts with a score. |

## Variables

`Variables()` returns `doc.variables`. See [Nodes](./nodes.md#variable-records) for every field.

```lua
local doc = LewaParser.Parse([[
	local count = 1
	local function add(a, b)
		return a + b + count
	end
	print(add(2, 3))
]])

for _, variable in ipairs(doc:Variables()) do
	print(variable.name, tostring(variable.kind), variable.reads, variable.writes)
end
-- count Symbol("VariableKinds.Local") 1 0
-- add Symbol("VariableKinds.LocalFunction") 1 0
-- a Symbol("VariableKinds.Parameter") 1 0
-- b Symbol("VariableKinds.Parameter") 1 0
```

## Type annotations

`TypeAnnotations(inferTypes?)` returns a record for each explicit type annotation. Set `inferTypes` to `true` to add inferred records. The default is `false`.

Each record has these fields:

| Field | Type | Description |
| --- | --- | --- |
| `kind` | symbol | From `Enums.TypeAnnotationKinds`. |
| `name` | string? | Name of the variable, parameter, return, alias, or declare item. |
| `type_` | node | Type node. |
| `text` | string | Source text of the type node. |
| `variable` | variable? | Linked variable record when there is one. |
| `owner` | node | Node that owns the annotation. |
| `inferred` | boolean | `true` for inferred records. |

Annotation kinds are `Local`, `Parameter`, `LoopVariable`, `Return`, `Vararg`, `Cast`, `ConditionalBinding`, `TypeAlias`, `Declare`, `Const`, and `Expression`.

```lua
local E = LewaParser.Enums
local doc = LewaParser.Parse([[
	local count: number = 1
	local function add(a: number, b: number): number
		return a + b
	end
	return add(count, 2)
]])

for _, item in ipairs(doc:TypeAnnotations()) do
	print(tostring(item.kind), item.name, item.text)
end
-- Symbol("TypeAnnotationKinds.Local") count number
-- Symbol("TypeAnnotationKinds.Parameter") a number
-- Symbol("TypeAnnotationKinds.Parameter") b number
-- Symbol("TypeAnnotationKinds.Return") add number
```

With `inferTypes = true`, the list also includes inferred records for unannotated locals, parameters, returns, and expressions. Inferred types appear as synthetic type nodes. You can unparse one with `doc:Unparse(item.type_)`.

```lua
local doc = LewaParser.Parse([[
	local count = 1
	local name = "a"
	print(name, count + 1)
]])

local inferred = doc:TypeAnnotations(true)
print(#inferred > #doc:TypeAnnotations()) -- true

for _, item in ipairs(inferred) do
	if item.inferred and item.name == "count" then
		print(item.text) -- number
	end
end
```

Explicit and inferred results use separate caches. Calling `TypeAnnotations()` never includes inferred records.

## Globals

`Globals()` returns one record per global name in first-use order.

| Field | Type | Description |
| --- | --- | --- |
| `name` | string | Global name. |
| `reads` | number | Read count. |
| `writes` | number | Write count. |
| `references` | array of nodes | Global expression nodes and function declaration names. |

A plain assignment counts as one write. A compound assignment counts as one read and one write. A read counts as a read.

```lua
local doc = LewaParser.Parse([[
	counter = 0
	counter += 1
	print(counter)
]])

for _, global in ipairs(doc:Globals()) do
	print(global.name, global.reads, global.writes, #global.references)
end
-- counter 2 2 3
-- print 1 0 1
```

## Functions and calls

`Functions()` returns every `Expressions.Function` node in source order, including the function node inside a function statement or local function statement.

`Calls()` returns every `Expressions.Call` node in source order.

```lua
local E = LewaParser.Enums
local doc = LewaParser.Parse([[
	local function greet(name)
		return "Hi " .. name
	end
	print(greet("Lewa"))
]])

print(#doc:Functions()) -- 1
print(#doc:Calls()) -- 2

for _, call in ipairs(doc:Calls()) do
	local callee = call.callee
	if callee.kind == E.Expressions.Global or callee.kind == E.Expressions.Local then
		print(callee.name, #call.args)
	end
end
-- print 1
-- greet 1
```

For a call node, `call.method` is a string when the call uses `:`, and `nil` otherwise. `call.callee` is the object expression for a method call.

## Requires

`Requires()` finds top-level calls to the global `require` and turns static arguments into normalized paths.

Each record has these fields:

| Field | Type | Description |
| --- | --- | --- |
| `node` | node | The call node. |
| `argument` | node? | First argument node. |
| `raw` | string | Raw argument text. |
| `path` | string? | Normalized path when the argument is static. |
| `kind` | symbol | One of `Enums.RequireKinds`. |
| `location` | location? | Call location. |
| `line`, `column` | number | 0-based start of the call. |
| `target`, `confidence` | added by Project | Resolved file id and confidence. |

Require kinds:

| Kind | Example | Path |
| --- | --- | --- |
| `Script` | `require(script.Parent.Util)` | `script.Parent.Util` |
| `Game` | `require(game.ReplicatedStorage.Config)` | `game.ReplicatedStorage.Config` |
| `Path` | `require(ReplicatedStorage.Util)` | `ReplicatedStorage.Util` |
| `String` | `require("./Util")` | `./Util` |
| `Computed` | `require(name)` | `nil` |

Static path forms include field access, bracket string access, parentheses, and `:WaitForChild("Name")` or `:FindFirstChild("Name")` suffixes.

```lua
local E = LewaParser.Enums
local doc = LewaParser.Parse([[
	local a = require(script.Parent.Util)
	local b = require(script.Parent:WaitForChild("Config"))
	local c = require("./tools")
	local d = require(name)
	local e = require(ReplicatedStorage.Shared.Helper)
]])

for _, req in ipairs(doc:Requires()) do
	print(req.raw, req.path, tostring(req.kind))
end
-- script.Parent.Util script.Parent.Util Symbol("RequireKinds.Script")
-- script.Parent:WaitForChild("Config") script.Parent.Config Symbol("RequireKinds.Script")
-- "./tools" ./tools Symbol("RequireKinds.String")
-- name nil Symbol("RequireKinds.Computed")
-- ReplicatedStorage.Shared.Helper ReplicatedStorage.Shared.Helper Symbol("RequireKinds.Path")
```

A string literal equal to `script` or starting with `script.` gets kind `Script`. A string literal equal to `game` or starting with `game.` gets kind `Game`. Other string literals get `String`. A bare global name is dynamic, so it gets `Computed` with no path.

`Requires()` finds calls when all of these are true:

- `require` is the global callee.
- The call does not use method syntax.
- The call has at least one argument.

:::note
Calls such as `obj.require("x")`, calls with a local variable named `require`, and `require()` with no arguments are not included. The string call form `require "x"` is included.
:::

## Unused variables

`UnusedVariables()` reports local bindings that are never read. It checks locals, parameters, and local functions.

The check skips these bindings:

- Implicit bindings, such as `self`.
- Exported bindings.
- Names that match `options.ignorePattern`. The default pattern is `^_`, so `_ignored` is skipped.

A local function counts as used only when it is read outside its own body. A recursive function that nothing else calls is reported as unused.

Each issue has `kind`, `reason`, `name`, `variable`, `location`, `message`, and `severity` (`Warning`).

| Kind | When |
| --- | --- |
| `Issues.UnusedVariable` | A local is never read. |
| `Issues.UnusedParameter` | A parameter is never read. |
| `Issues.UnusedFunction` | A local function is never used. |

| Reason | When |
| --- | --- |
| `Reasons.NeverRead` | The binding is never read. |
| `Reasons.AssignedButNotUsed` | The local is written after declaration but never read. |

```lua
local doc = LewaParser.Parse([[
	local used = 1
	local never = 2
	local assigned = 3
	assigned = 4
	local _ignored = 5
	print(used)
]])

for _, issue in ipairs(doc:UnusedVariables()) do
	print(issue.name, tostring(issue.reason), issue.message)
end
-- never Symbol("Reasons.NeverRead") variable 'never' is never used
-- assigned Symbol("Reasons.AssignedButNotUsed") variable 'assigned' is assigned but never used
```

Unused parameters use kind `UnusedParameter` and message `parameter 'name' is never used`. Unused local functions use kind `UnusedFunction` and message `local function 'name' is never used`.

Set a custom pattern:

```lua
local doc = LewaParser.Parse("local skipMe = 1", { ignorePattern = "^skip" })
print(#doc:UnusedVariables()) -- 0

local all = LewaParser.Parse("local _x = 1", { ignorePattern = "" })
print(#all:UnusedVariables()) -- 1
```

## Shadowing

`Shadowing()` reports a local declaration that hides another local with the same name.

Each issue has kind `ShadowedName`, severity `Info`, `name`, `variable` (the new binding), `shadowed` (the outer binding), `location`, and a message.

```lua
local doc = LewaParser.Parse([[
	local x = 1
	do
		local x = 2
		print(x)
	end
	print(x)
]])

for _, issue in ipairs(doc:Shadowing()) do
	print(issue.message, issue.location.begin.line + 1)
end
-- 'x' shadows an outer variable with the same name 3
```

Implicit `self` bindings are not reported.

## Unreachable code

`Unreachable()` reports the first statement after `return`, `break`, or `continue` in the same block. Each block reports at most one unreachable issue.

Each issue has kind `UnreachableCode`, severity `Warning`, `node`, `location`, and a message such as `unreachable code after return`.

```lua
local doc = LewaParser.Parse([[
	local function run()
		return 1
		print("never")
	end
]])

for _, issue in ipairs(doc:Unreachable()) do
	print(issue.message, issue.location.begin.line + 1)
end
-- unreachable code after return 3
```

## Audit

`Audit()` combines the results of `UnusedVariables()`, `Shadowing()`, and `Unreachable()`, then sorts them by location.

```lua
local doc = LewaParser.Parse([[
	local outer = 1
	do
		local outer = 2
		print(outer)
	end
	return outer
	print("after return")
]])

for _, issue in ipairs(doc:Audit()) do
	print(tostring(issue.kind), issue.location.begin.line + 1, issue.message)
end
-- Symbol("Issues.ShadowedName") 3 'outer' shadows an outer variable with the same name
-- Symbol("Issues.UnreachableCode") 7 unreachable code after return
```

Audit issues keep the original kind, severity, message, and fields. It does not run lint rules. Use [Rules](./rules.md) for rule issues.

## Complexity

`Complexity()` returns a table with these counts:

| Field | Type | Meaning |
| --- | --- | --- |
| `lines` | number | Number of lines. Empty source has `0` lines. |
| `bytes` | number | Source length in bytes. |
| `statements` | number | Statement node count. |
| `functions` | number | Function expression node count. |
| `loops` | number | Count of `for`, `for-in`, `while`, and `repeat` nodes. |
| `branches` | number | Loops plus `if` statements (one per `elseif` too) plus `if` expressions (one per `elseif` too). |
| `maxNesting` | number | Deepest nesting of control nodes and function expressions. |
| `score` | number | `1 + branches + loops`. |

```lua
local doc = LewaParser.Parse([[
	local function f(a, b)
		if a > b then
			for i = 1, a do
				if i % 2 == 0 then return i end
			end
		end
		return b
	end
	local unused = 1
	print(f(3, 1))
]])

local stats = doc:Complexity()
print(stats.lines) -- 11
print(stats.bytes) -- 158
print(stats.statements) -- 8
print(stats.functions) -- 1
print(stats.loops) -- 1
print(stats.branches) -- 3
print(stats.maxNesting) -- 4
print(stats.score) -- 5
```

## Build a small report

```lua
local doc = LewaParser.Parse(source)
local lines = {}

for _, issue in ipairs(doc:Audit()) do
	local line = issue.location and (issue.location.begin.line + 1) or 0
	table.insert(lines, string.format("%d: %s", line, issue.message))
end

local stats = doc:Complexity()
table.insert(lines, string.format("score: %d", stats.score))

for _, line in ipairs(lines) do
	print(line)
end
```

## Next steps

- [Rules](./rules.md): run lint rules and apply fixes.
- [Projects](./project.md): run analysis across many files.
- [Doc API](/api/Doc): generated method list.
