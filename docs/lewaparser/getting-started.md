---
description: "Parse, edit, lint, and analyze Luau code with LewaParser, and build a multi-file project."
---

# Getting Started

LewaParser parses Luau source into a tree with node locations, scopes, and variable records. It can search and edit the tree, turn it back into source text, run lint rules and fixes, infer types, and build a graph of `require` edges across many files.

## Installation

LewaParser does not have a Wally package yet. Add the module tree to your Roblox project:

1. Copy `LewaParser/src` into `ReplicatedStorage`.
2. Name the root module `LewaParser`. `init.luau` is the root `ModuleScript`. The other files and folders are its children.
3. Require it:

```lua
local ReplicatedStorage = game:GetService("ReplicatedStorage")
local LewaParser = require(ReplicatedStorage.LewaParser)
```

With Rojo, sync the `LewaParser/src` directory as a module tree named `LewaParser`.

## Module exports

```lua
LewaParser.Version          -- "1.0.0"
LewaParser.Enums            -- all symbol enums
LewaParser.Edits            -- edit constructors
LewaParser.Rules            -- rules, patterns and packs
LewaParser.Project          -- multi-file project layer
LewaParser.Parse(src, opts?) -- parse one file and return a Doc
LewaParser.new(opts?)       -- a reusable parser with default options
LewaParser.Unparse(node?, indent?) -- turn a node or tree into source text
```

`LewaParser.Parse` and `LewaParser.new` are the normal entry points.

## Parse code

```lua
local doc = LewaParser.Parse([[
	local count = 1
	print(count)
]])

print(doc.ok) -- true
print(#doc.errors) -- 0

for _, node in ipairs(doc:Find(LewaParser.Enums.Statements.Local)) do
	print(node.names[1], doc:Text(node))
end
-- count local count = 1
```

A `Doc` is one parsed source file. It holds the source, the root `Block` node, syntax errors, comments, tokens, and local variable records.

### Handle syntax errors

The parser does not throw on bad Luau syntax. It returns a Doc with `ok = false` and fills `doc.errors`. The parser also recovers so later statements are still available.

```lua
local bad = LewaParser.Parse("local = 1")

print(bad.ok) -- false
for _, err in ipairs(bad.errors) do
	print(err.location.begin.line + 1, err.message)
end

print(#bad.root.statements) -- 1
```

:::note
Locations use 0-based line and column numbers. Add `1` before you show a line number to a user.
:::

## Walk and find nodes

Use `doc:Walk` when you want every node. Use `doc:Find` when you want nodes of one kind or several kinds.

```lua
local doc = LewaParser.Parse([[
	local function greet(name)
		return "Hi " .. name
	end
	print(greet("Lewa"))
]])

local E = LewaParser.Enums

doc:Walk(function(node, parent, depth)
	if node.kind == E.Expressions.Call then
		print("call at depth", depth, doc:Text(node))
	end
end)

local calls = doc:Find(E.Expressions.Call)
print(#calls) -- 2

local loops = doc:Find(E.Statements.For)
print(#loops) -- 0
```

`Walk(visitor)` visits each node in pre-order depth-first. The visitor gets `(node, parent, depth)`. `Find(kindOrKinds)` returns nodes in source order.

See [Documents](./documents.md) for all Doc methods and [Nodes](./nodes.md) for node fields.

## Read and write source

Use edits to change part of a file and keep the rest of the text as it is.

```lua
local doc = LewaParser.Parse([[
	local count = 1
	print(count)
]])

local localNode = doc:Find(LewaParser.Enums.Statements.Local)[1]
local edit = doc:Replace(localNode, "local count = 10")

local newSource, err = doc:Apply({ edit })
print(newSource)
--	local count = 10
--	print(count)
print(err) -- nil
```

Use `doc:Unparse()` when you want clean source from the whole tree. It does not keep comments or original whitespace.

```lua
local doc = LewaParser.Parse([[
	local   x = 1
	return x
]])
print(doc:Unparse())
-- local x = 1
-- return x
```

See [Edits](./edits.md) and [Unparser](./unparser.md).

## Analyze code

`Doc` has analysis methods. They cache their result because a `Doc` never changes.

```lua
local doc = LewaParser.Parse([[
	local unused = 1
	local function greet(name: string)
		return "hi " .. name
	end
	print(greet("Lewa"))
]])

for _, issue in ipairs(doc:UnusedVariables()) do
	print(issue.message) -- variable 'unused' is never used
end

local stats = doc:Complexity()
print(stats.functions) -- 1
print(stats.statements > 0) -- true

for _, call in ipairs(doc:Calls()) do
	print(doc:Text(call))
end
```

See [Analysis](./analysis.md) for every analysis method.

## Run rules

Define a rule, pass it in parse options, then run and fix it.

```lua
local E = LewaParser.Enums
local Rules = LewaParser.Rules

local noPrint = Rules.define({
	id = "my.no-print",
	title = "Avoid print",
	severity = E.Severity.Warning,
	confidence = E.Confidence.Exact,
	appliesTo = E.Expressions.Call,
	check = function(ctx, node)
		local callee = node.callee
		if callee.kind == E.Expressions.Global and callee.name == "print" then
			return {
				kind = "my.NoPrint",
				message = "avoid print",
				node = callee,
			}
		end
		return nil
	end,
	fix = function(ctx, issue)
		return ctx:Replace(issue.node, "log")
	end,
})

local doc = LewaParser.Parse([[
	print(1)
	print(2)
]], { rules = { noPrint } })

local issues = doc:RunRules()
print(#issues) -- 2

local fixed, err = doc:FixRules()
print(fixed)
--	log(1)
--	log(2)
print(err) -- nil
```

LewaParser has a built-in `ConditionalBindings` pack. It adds `if local x = expr then`, `if const x = expr then`, `while local x = expr do`, and an assignment rule for `const` bindings. See [Rules](./rules.md).

## Work with multiple files

`LewaParser.Project.new` parses many files, resolves `require` edges, and answers graph questions.

```lua
local project = LewaParser.Project.new({
	Main = [[
		local Util = require(script.Parent.Util)
		local Config = require(script.Parent.Config)
		print(Util.run(Config.value))
	]],
	Util = [[
		local Config = require(script.Parent.Config)
		return { run = function(v) return v + Config.value end }
	]],
	Config = "return { value = 1 }",
})

print(#project:Files()) -- 3
print(table.concat(project:Dependencies("Main"), ", ")) -- Util, Config
print(table.concat(project:Dependents("Config"), ", ")) -- Main, Util
print(table.concat(project:Orphans(), ", ")) -- Main
print(project:ModuleType("Config").text) -- {value: number}
```

See [Projects](./project.md).

## Key concepts

| Term | Meaning |
| --- | --- |
| `Doc` | One parsed source file. |
| Node | One tree item with `kind`, `startIndex`, `endIndex`, `location`, and kind-specific fields. |
| Enum symbol | An opaque value such as `Enums.Statements.Local`. Compare with `==`. |
| `location` | 0-based line and column positions. |
| Edit | `{ startIndex, endIndex, text }` with 1-based byte indexes and an inclusive end. |
| Rule | A lint check with an optional fix. |
| Pack | A group of rules and syntax features. |
| Project | A set of files with resolved `require` edges. |

## Guide map

| Guide | Covers |
| --- | --- |
| [Documents](./documents.md) | Parse options, Doc fields, walk, find, comments, errors, variables. |
| [Nodes](./nodes.md) | Node fields for statements, expressions, types, tables, and variables. |
| [Edits](./edits.md) | Replace, remove, insert, apply, diff, rename, edit records. |
| [Unparser](./unparser.md) | Turn trees and nodes back into Luau source. |
| [Analysis](./analysis.md) | Variables, globals, calls, requires, unused checks, complexity, audit. |
| [Rules](./rules.md) | Rules, fixes, context, patterns, packs, conditional bindings. |
| [Projects](./project.md) | Multi-file graphs, resolution, queries, cross-file fixes, types. |
| [Reference](./reference.md) | Enums, options, and shared types. |

Open **API** in the top bar for the generated class reference: [LewaParser](/api/LewaParser), [Doc](/api/Doc), [Rules](/api/Rules), [Project](/api/Project), [Unparser](/api/Unparser).

## Next steps

- [Documents](./documents.md): parse options, Doc fields, walk, and find.
- [Edits](./edits.md): change source text by byte range.
- [Rules](./rules.md): define rules and fix issues.
- [LewaParser API](/api/LewaParser): generated class reference.
