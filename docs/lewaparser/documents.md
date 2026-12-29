---
description: "Use Doc objects: parse options, fields, errors, comments, tokens, variables, and traversal methods."
---

# Documents

`LewaParser.Parse(source, options?)` returns a [Doc](/api/Doc). A Doc is one parsed source file. It holds the source text, the root block node, errors, comments, tokens, and local variable records. It also has methods for walking, finding, editing, and analysis.

Use `LewaParser.new(options?)` when you parse many files with the same options:

```lua
local parser = LewaParser.new({
	indent = "  ",
	ignorePattern = "^_",
})

local first = parser:Parse("local x = 1")
local second = parser:Parse("local y = 2", { indent = "\t" })

print(first.options.indent) -- "  "
print(second.options.indent) -- "\t"
```

Options passed to `parser:Parse` are merged over the parser options for that call.

## Parse options

Pass an options table to `LewaParser.Parse`, `LewaParser.new`, `Project.new`, or `Doc:Reparse`.

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `indent` | string? | four spaces | Indent string used by `Unparse`. |
| `ignorePattern` | string? | `"^_"` | Lua pattern for names that `UnusedVariables` skips. |
| `builtin` | boolean? | `true` | Set to `false` to parse base Luau without built-in packs. |
| `passes` | number? | `1` | Number of fix passes for `FixRules`. |
| `rules` | rule spec, array, or option map? | none | Rules to run on this Doc. |
| `packs` | pack spec or array? | none | Extra packs for this Doc. |
| `syntax` | feature spec or array? | none | Extra syntax features for this Doc. |
| `paths` | table? | none | Project require path map for `Project.new`. |
| `duplicatesMinLength` | number? | `20` | Minimum function text length for duplicate checks. |
| `recursionLimit` | number? | `1000` | Parser recursion limit. |
| `errorLimit` | number? | `100` | Maximum number of parse errors to collect. |
| `noErrorLimit` | boolean? | `false` | Set to `true` to allow up to 1,000,000 errors. |
| `typeLengthLimit` | number? | `1000` | Maximum type node count before a parse error. |
| `storeCstData` | boolean? | `false` | Store concrete syntax positions on supported nodes. |
| `captureComments` | boolean? | `true` | Collect comments in `doc.comments`. |
| `allowDeclarationSyntax` | boolean? | `false` | Parse `declare name: type` and `declare function` forms. |
| `integerLiterals` | boolean? | `false` | Parse integer literals such as `123i`. |
| `parseFragment` | table? | none | Fragment settings `{ resumePosition?, localStack? }`. |

### Option examples

Custom indentation:

```lua
local doc = LewaParser.Parse([[
	do
	local x = 1
	end
]], { indent = "  " })
print(doc:Unparse())
-- do
--   local x = 1
-- end
```

Turn off underscore ignoring:

```lua
local doc = LewaParser.Parse("local _unused = 1", { ignorePattern = "" })
print(#doc:UnusedVariables()) -- 1
```

Parse base Luau without built-in packs:

```lua
local base = LewaParser.Parse("if local x = 1 then print(x) end", { builtin = false })
print(base.ok) -- false
print(#base.errors) -- 1
```

Allow declaration syntax and integer literals:

```lua
local doc = LewaParser.Parse([[
	declare flag: boolean
	return 123i
]], {
	allowDeclarationSyntax = true,
	integerLiterals = true,
})
print(doc.ok) -- true
print(doc:Find(LewaParser.Enums.Expressions.Integer)[1].low) -- 123
```

Turn comment collection off:

```lua
local doc = LewaParser.Parse([[
	-- note
	local x = 1
]], { captureComments = false })
print(#doc.comments) -- 0
```

Collect concrete syntax data:

```lua
local doc = LewaParser.Parse("local x = 1", { storeCstData = true })
print(doc.root.statements[1].cst ~= nil) -- true
```

## Doc fields

| Field | Type | Description |
| --- | --- | --- |
| `source` | string | The original source text. |
| `root` | node | Root `Block` node. |
| `errors` | array | Parse error records. Empty when `ok` is `true`. |
| `ok` | boolean | `true` when `#errors == 0`. |
| `comments` | array | Captured comments. Enabled by default. |
| `hotcomments` | array | Hot comments such as `--!strict`. |
| `tokens` | array | Token records. |
| `tokenCount` | number | Number of tokens. |
| `variables` | array | Local variable records. |
| `options` | table | Options used for this document. |

```lua
local doc = LewaParser.Parse([[
	local x = 1
	return x
]])

print(doc.source)
print(doc.ok) -- true
print(doc.root.kind == LewaParser.Enums.Statements.Block) -- true
print(#doc.errors, #doc.comments, #doc.hotcomments) -- 0 0 0
print(doc.tokenCount) -- 7
print(#doc.variables) -- 1
print(type(doc.options)) -- table
```

### Errors

Each error record has these fields:

| Field | Type | Description |
| --- | --- | --- |
| `message` | string | Error text. |
| `hint` | string? | Optional hint. |
| `location` | location? | 0-based begin and end positions. |
| `kind` | string? | Optional error kind. |

```lua
local doc = LewaParser.Parse("local x = ")

print(doc.ok) -- false
local err = doc.errors[1]
print(err.message) -- expected expression after '='
print(err.location.begin.line, err.location.begin.column) -- 0 10
```

The parser recovers from many syntax errors. Error nodes (`Enums.Statements.Error` and `Enums.Expressions.Error`) can hold partial nodes while later statements still parse.

```lua
local doc = LewaParser.Parse([[
	local a = = 2
	local b = 3
]])

print(doc.ok) -- false
local first = doc.root.statements[1]
print(first.kind == LewaParser.Enums.Statements.Error) -- true
print(first.statements[1].kind == LewaParser.Enums.Statements.Local) -- true
print(doc.root.statements[2].names[1]) -- b
```

### Comments and hot comments

A comment record has `text`, `raw`, `isLong`, `startIndex`, `endIndex`, and `location`.

A hot comment record has `name`, `value?`, `location?`, `comment`, and `header?`. `header` is `true` when the comment is before the first token.

```lua
local doc = LewaParser.Parse([[
	--!strict
	-- note
	local x = 1
]])

print(#doc.comments) -- 2
print(doc.comments[2].text) -- " note"

local hot = doc.hotcomments[1]
print(hot.name) -- strict
print(hot.header) -- true
```

### Tokens

Each token record has `kind` (number), `startIndex`, `endIndex`, `line`, `column`, `endLine`, `endColumn`, `value`, and `raw`. Some tokens also have `parseResult`, `isInteger`, `low`, `high`, `quoteStyle`, or `blockDepth`.

```lua
local doc = LewaParser.Parse("local x = 1")
local first = doc.tokens[1]
print(first.raw) -- local
print(first.line, first.column) -- 0 0
```

### Variables

A variable record describes one local binding. See [Nodes](./nodes.md#variable-records) for every field.

```lua
local doc = LewaParser.Parse([[
	local count = 1
	print(count)
]])
local variable = doc.variables[1]

print(variable.name) -- count
print(variable.reads, variable.writes) -- 1 0
print(variable.kind == LewaParser.Enums.VariableKinds.Local) -- true
```

## Walk and find

| Method | Returns | Description |
| --- | --- | --- |
| `Walk(visitor)` | Doc | Visit every node in depth-first pre-order with `(node, parent, depth)`. |
| `Find(kindOrKinds)` | array of nodes | Return matching nodes in source order. Accepts one symbol or an array. |
| `Is(node, kind)` | boolean | `true` when `node` is not `nil` and has the kind. |
| `Parent(node)` | node? | Return the parent node, or `nil` for the root. |
| `At(line, column)` | node? | Return the deepest node at a 0-based line and column. Begin is inclusive, end is exclusive. |
| `Text(node?)` | string | Return the source text of a node, or the full source when `node` is `nil`. |

:::note
`location` fields and `At(line, column)` use 0-based lines and columns. `At` includes the begin position and excludes the end position.
:::

```lua
local doc = LewaParser.Parse([[
	local x = 1
	print(x)
]])

doc:Walk(function(node, parent, depth)
	-- parent is nil for the root
	-- depth is 0 for the root
end)

local E = LewaParser.Enums
local locals = doc:Find(E.Statements.Local)
local calls = doc:Find(E.Expressions.Call)

print(doc:Is(locals[1], E.Statements.Local)) -- true
print(doc:Parent(locals[1]) == doc.root) -- true
print(doc:Parent(doc.root)) -- nil
print(doc:Text(locals[1])) -- local x = 1
print(doc:Text()) -- the full source

local node = doc:At(0, 2)
print(node == locals[1]) -- true
```

Find several kinds at once:

```lua
local found = doc:Find({
	LewaParser.Enums.Statements.Local,
	LewaParser.Enums.Expressions.Call,
})

for _, node in ipairs(found) do
	print(tostring(node.kind), doc:Text(node))
end
```

`Walk` returns the same Doc, so you can chain calls.

## Reparse

`Reparse(source)` parses new source with the same options and returns a new Doc. It does not change the original Doc.

```lua
local doc = LewaParser.Parse("local x = 1", { indent = "  " })
local nextDoc = doc:Reparse("local y = 2")

print(nextDoc:Unparse()) -- local y = 2
print(nextDoc.options.indent) -- "  "
```

## Caching

Analysis methods cache their results on the Doc, including `Globals`, `Functions`, `Calls`, `Requires`, `UnusedVariables`, `Audit`, `Shadowing`, `Unreachable`, `Complexity`, `TypeAnnotations`, and `RunRules()` with no options argument. A Doc does not change, so repeat calls return the same tables.

If you need to analyze new source, call `Reparse` and use the new Doc.

## Next steps

- [Nodes](./nodes.md): inspect every node kind and field.
- [Edits](./edits.md): create edit records and apply them.
- [Analysis](./analysis.md): use built-in analysis methods.
- [Doc API](/api/Doc): generated method list.
