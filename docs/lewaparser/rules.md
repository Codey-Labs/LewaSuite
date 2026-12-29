---
description: "Define lint rules, return issues, apply fixes, use patterns and packs, and run rules across files."
---

# Rules and Packs

[Rules](/api/Rules) is the lint backend. You can define rules, group rules and syntax features into packs, and run or fix them on a [Doc](/api/Doc) or a [Project](./project.md).

## Quick start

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
print(issues[1].ruleId) -- my.no-print
print(issues[1].message) -- avoid print

local fixed, err = doc:FixRules()
print(fixed)
--	log(1)
--	log(2)
print(err) -- nil
```

## Define a rule

`Rules.define(spec)` checks and normalizes a rule. It freezes the result.

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `id` | string | yes | Non-empty rule name. |
| `title` | string? | no | Short title. Default is `id`. |
| `description` | string? | no | Longer description. |
| `severity` | symbol? | no | `Enums.Severity.*`. Default is `Warning`. |
| `confidence` | symbol? | no | `Enums.Confidence.*`. Default is `Exact`. |
| `appliesTo` | symbol, array, predicate, or pattern? | no | Pre-filter for nodes. |
| `check` | function? | yes | Function `(ctx, node)` that returns issues or `nil`. |
| `fix` | function? | no | Function `(ctx, issue, node?)` that returns an edit, edits, or `nil`. |

`id` must be a non-empty string. `check` must be a function. Missing or wrong fields raise an error.

### appliesTo values

| Value | Effect |
| --- | --- |
| omitted or `"*"` | Call `check` for every node. |
| `Enums.Expressions.Call` | Call `check` only for nodes of that kind. |
| array of symbols | Call `check` for nodes of any listed kind. |
| predicate function | Call `check` when the predicate returns `true`. |
| pattern table `{ kind?, where? }` | Call `check` when the node matches the kind and predicate. |

The engine groups rules by node kind, so one walk runs every matching rule.

## Return values from check

A `check` function can return:

| Return | Result |
| --- | --- |
| `nil` | No issue. |
| string | One issue with that message. |
| issue table | One issue. |
| array of issue tables | One issue per entry. |

An issue table can hold any fields you need. The engine fills in these fields when missing:

| Field | Source |
| --- | --- |
| `ruleId` | Rule `id`. |
| `rule` | Rule table. |
| `title` | Rule `title`. |
| `severity` | Rule `severity`. |
| `confidence` | Rule `confidence`. |
| `node` | The node that was visited. |
| `message` | Rule `title`. |
| `location` | `node.location`. |

Common issue fields include `kind`, `reason`, `name`, `variable`, `shadowed`, `node`, `location`, and `edits`. You can add custom fields. They stay on the issue table.

`check` must return a message or a `kind` for an issue table. If both are missing and the table is not an array, the engine drops it.

## Fix issues

A `fix` function gets `(ctx, issue, node)` and returns an edit, an array of edits, or `nil`.

- If `issue.edits` is set, the engine uses those edits first.
- Otherwise, the engine calls the rule's `fix` function.
- A fix can return `nil` to leave the issue unchanged.

```lua
fix = function(ctx, issue)
	return ctx:Replace(issue.node, "log")
end,
```

Use several edits when one fix changes more than one range:

```lua
fix = function(ctx, issue)
	return {
		ctx:Remove(issue.node),
		ctx:InsertAfter(issue.node, " -- changed"),
	}
end,
```

:::caution
`FixRules` applies the collected edits with `doc:Apply`. If edits overlap or have a bad range, `FixRules` returns `nil` and the apply error.
:::

### Multiple passes

Set `passes` in the parse or run options to repeat fix and reparse. The default is `1`.

```lua
local fixed, err = doc:FixRules(nil, { passes = 2 })
```

On the first pass, the explicit issue list is used when you pass one. Later passes run all active rules on the reparsed source.

## Rule context

`check` and `fix` get a context object with:

| Member | Description |
| --- | --- |
| `ctx.doc` | The Doc being checked. |
| `ctx.source` | The full source string. |
| `ctx.Enums` | The enum table. |
| `ctx.resolution` | Active packs, rules, and syntax features. |
| `ctx.options` | Active options table. |
| `ctx:Parent(node)` | Parent node, or `nil`. |
| `ctx:Text(node?)` | Source text of a node, or full source. |
| `ctx:Find(kindOrKinds)` | Matching nodes in source order. |
| `ctx:IsInside(node, kind)` | `true` when the node is `kind` or sits inside a `kind` node. |
| `ctx:Children(node)` | Direct child nodes in source order. |
| `ctx:Apply(edits)` | Apply edits to the Doc source. |
| `ctx:Replace(node, text)` | Create a replace edit. |
| `ctx:Remove(node)` | Create a remove edit. |
| `ctx:InsertBefore(node, text)` | Create an insert-before edit. |
| `ctx:InsertAfter(node, text)` | Create an insert-after edit. |

```lua
local E = LewaParser.Enums
local Rules = LewaParser.Rules

local printRule = Rules.define({
	id = "my.print-parent",
	appliesTo = E.Expressions.Global,
	check = function(ctx, node)
		if node.name ~= "print" then
			return nil
		end
		local insideCall = ctx:IsInside(node, E.Expressions.Call)
		local parent = ctx:Parent(node)
		return {
			message = string.format("print inside call: %s, parent children: %d", tostring(insideCall), #ctx:Children(parent)),
			name = node.name,
		}
	end,
})

local doc = LewaParser.Parse("print(1)")
local issues = doc:RunRules({ rules = { printRule } })
print(issues[1].message) -- print inside call: true, parent children: 2
```

## Patterns

`Rules.pattern(spec)` builds a reusable node predicate. `Rules.Pattern` has these helpers:

| Function | Description |
| --- | --- |
| `Pattern.compile(spec)` | Build a predicate from a pattern spec. |
| `Pattern.all(...)` | `true` when every matcher matches. |
| `Pattern.any(...)` | `true` when any matcher matches. |
| `Pattern.field(name, matcher)` | Match `node[name]` with another matcher. |
| `Pattern.negate(matcher)` | `true` when the matcher does not match. |

A pattern spec is one of:

- A node kind symbol.
- An array of pattern specs. The array matches when any entry matches.
- A predicate function `(node) -> boolean`.
- A table `{ kind = symbol or array, where = predicate }`.

```lua
local E = LewaParser.Enums
local Rules = LewaParser.Rules
local Pattern = Rules.Pattern

local isPrintCall = Rules.pattern({
	kind = E.Expressions.Call,
	where = function(node)
		local callee = node.callee
		return callee.kind == E.Expressions.Global and callee.name == "print"
	end,
})

local doc = LewaParser.Parse([[
	print(1)
	log(2)
]])
local calls = doc:Find(E.Expressions.Call)

print(isPrintCall(calls[1])) -- true
print(isPrintCall(calls[2])) -- false

local isPrintField = Pattern.all(
	E.Expressions.Call,
	Pattern.field("callee", function(callee)
		return callee and callee.kind == E.Expressions.Global and callee.name == "print"
	end)
)

print(isPrintField(calls[1])) -- true
print(Pattern.negate(isPrintCall)(calls[2])) -- true
print(Pattern.any(E.Expressions.Number, E.Expressions.String)(calls[1])) -- false
```

Use a pattern as `appliesTo`:

```lua
local bigNumberRule = Rules.define({
	id = "my.big-number",
	appliesTo = Rules.pattern({
		kind = E.Expressions.Number,
		where = function(node)
			return node.value > 10
		end,
	}),
	check = function(_ctx, _node)
		return { message = "big number" }
	end,
})

local doc = LewaParser.Parse("local x = 1 + 20 + 300")
local issues = doc:RunRules({ rules = { bigNumberRule } })
print(#issues) -- 2
```

## Packs

`Rules.pack(spec)` groups rules and syntax features under one id.

| Field | Type | Description |
| --- | --- | --- |
| `id` | string | Non-empty pack id. Required. |
| `title` | string? | Pack title. Default is `id`. |
| `description` | string? | Longer description. |
| `rules` | rule spec, array of rules, or `nil` | Rules in the pack. |
| `syntax` | feature spec, array of features, or `nil` | Syntax features in the pack. |

```lua
local pack = Rules.pack({
	id = "my.pack",
	title = "My pack",
	rules = { noPrint },
})

local doc = LewaParser.Parse("print(1)", { packs = { pack } })
print(#doc:RunRules()) -- 1
```

### Syntax features

A syntax feature can extend the parser. It needs an `id` and one or more hooks:

| Hook | Signature |
| --- | --- |
| `parseCondition` | `(p, mode?) -> node or scope record or nil` |
| `parseStatement` | `(p) -> node or nil` |
| `parsePrefix` | `(p) -> node or nil` |

A condition hook can return a node, or a scope record `{ node, enterScope?, leaveScope? }`. `p` is the parser state. The parser state has `parseExpr`, `parsePrefix`, `parseStatement`, `parseCondition`, and other helpers in `p.ops`.

The built-in `ConditionalBindings` pack is a complete example of a syntax feature and a rule in one pack.

### Built-in packs

`Rules.builtin` is the list of built-in packs. `Rules.packs` maps pack names to packs. The current built-in pack is `Rules.packs.ConditionalBindings`.

It provides:

- Syntax for `if local x = expr then ... end`, `if const x = expr then ... end`, `elseif local x = expr then ... end`, `while local x = expr do ... end`, `while const x = expr do ... end`, and the `if local x = expr then a else b` expression form.
- A rule `luau.conditional-bindings.const-assignment` with severity `Error`. It reports assignment to a `const` binding.
- `const` is a contextual keyword. A variable named `const` still works in conditions.

It is on by default. Set `builtin = false` to parse base Luau without it.

```lua
local E = LewaParser.Enums

local doc = LewaParser.Parse([[
	if local x = 1 then
		print(x)
	end
	if const limit = 2 then
		limit = 3
	end
]])

print(doc.ok) -- true

for _, issue in ipairs(doc:RunRules()) do
	print(issue.ruleId, issue.severity == E.Severity.Error, issue.message)
end
-- luau.conditional-bindings.const-assignment true cannot assign to const binding 'limit'

local base = LewaParser.Parse("if local x = 1 then print(x) end", { builtin = false })
print(base.ok) -- false
```

The built-in rule reports const assignments, including compound assignments. It has no fix. `FixRules` returns the source unchanged when the only issue comes from this rule.

## Rule options

`options.rules` accepts a rule spec, an array of rule specs, or a map of rule ids to option values. You can mix a rule array and a string-key map in one table.

| Option value | Effect |
| --- | --- |
| `false`, `"off"`, `"none"` | Disable the rule. |
| `true` | Keep the rule. |
| `"info"`, `"warn"`, `"warning"`, `"error"` | Keep the rule and change its severity. |

```lua
local doc = LewaParser.Parse("if const x = 1 then x = 2 end")

local off = doc:RunRules({
	rules = {
		["luau.conditional-bindings.const-assignment"] = false,
	},
})
print(#off) -- 0

local info = doc:RunRules({
	rules = {
		["luau.conditional-bindings.const-assignment"] = "info",
	},
})
print(info[1].severity == LewaParser.Enums.Severity.Info) -- true
```

Option rules and packs are added after built-in packs. A later entry with the same id replaces an earlier one. You can override a built-in rule or feature by using its id.

To turn off every built-in pack and rule, pass `builtin = false`:

```lua
local doc = LewaParser.Parse("if const x = 1 then x = 2 end")
print(#doc:RunRules({ builtin = false })) -- 0
```

## Run and fix

| Function | Description |
| --- | --- |
| `Rules.resolve(options?)` | Resolve packs, rules, and syntax into active sets `{ packs, rules, syntax }`. |
| `Rules.syntaxFor(options?)` | Get the active syntax features for parser options. |
| `Rules.run(doc, options?)` | Run all active rules in one tree walk. |
| `Rules.edits(doc, issues?, options?)` | Return the edits that fix the given issues, or all active issues. |
| `Rules.fix(doc, issues?, options?)` | Apply fixes and return new source, or `nil` and an error. |

On a Doc, use these methods:

| Method | Description |
| --- | --- |
| `doc:RunRules(options?)` | Run active rules. With no options, use the Doc options and cache the issue list. |
| `doc:FixRules(issues?, options?)` | Fix the given issues, or all active issues. Returns source or `nil` and an error. |

```lua
local doc = LewaParser.Parse("print(1)", { rules = { noPrint } })

local first = doc:RunRules()
print(doc:RunRules() == first) -- true, cached

local fresh = doc:RunRules({ rules = { noPrint } })
print(fresh ~= first) -- true, explicit options are not cached

local edits = Rules.edits(doc, first)
print(#edits) -- 1

local source, err = Rules.fix(doc, first)
print(source, err) -- log(1) nil
```

`Rules.run(doc, options?)` uses `options` or `doc.options`. Passing `nil` uses the Doc options. `Rules.edits` and `Rules.fix` use the issue list you pass, or run the active rules when you pass `nil`.

## Fix across files

Project methods run rules per file and add `fileId` to each issue:

```lua
local project = LewaParser.Project.new({
	A = "print(1)",
	B = "print(2)",
}, {
	rules = { noPrint },
})

local issues = project:RunRules()
for _, issue in ipairs(issues) do
	print(issue.fileId, issue.ruleId, issue.message)
end

local fixed = project:FixRules(issues)
for _, record in ipairs(fixed) do
	if record.source then
		print(record.fileId, record.source)
	else
		print(record.fileId, record.error)
	end
end
```

See [Projects](./project.md).

## Next steps

- [Projects](./project.md): run rules over many files.
- [Analysis](./analysis.md): built-in analysis methods.
- [Rules API](/api/Rules): generated method list.
