---
description: "Turn syntax trees and nodes back into Luau source with the LewaParser unparser."
---

# Unparser

The unparser turns a syntax tree or one node back into Luau source text. It builds clean source from node fields. It does not keep original comments or whitespace.

Use [edits](./edits.md) on the original source when you need to keep formatting.

## Unparse a document

`doc:Unparse(node?)` turns the given node into source. When `node` is `nil`, it unparses the root block, which is the full file. It uses the Doc's `indent` option.

```lua
local doc = LewaParser.Parse([[
	local   x = 1
	return x
]])

print(doc:Unparse())
-- local x = 1
-- return x
```

The default indent is four spaces. Pass a different `indent` option to `Parse` to change it:

```lua
local doc = LewaParser.Parse([[
	do
	local x = 1
	print(x)
	end
]], {
	indent = "  ",
})

print(doc:Unparse())
-- do
--   local x = 1
--   print(x)
-- end
```

## Module-level Unparse

`LewaParser.Unparse(node?, indentString?)` unparses any node. It is useful when you do not have a Doc or want a different indent for one call.

```lua
local doc = LewaParser.Parse("local x = 1 + 2")

print(LewaParser.Unparse(doc.root))
-- local x = 1 + 2

print(LewaParser.Unparse(doc.root, "  "))
-- local x = 1 + 2
```

When `node` is `nil`, `LewaParser.Unparse` returns an empty string.

```lua
print(LewaParser.Unparse(nil) == "") -- true
```

## Unparse one node

You can unparse a statement, an expression, a type node, or a table item.

```lua
local E = LewaParser.Enums
local doc = LewaParser.Parse([[
	local x: number = 1 + 2
	return x
]])

local localNode = doc:Find(E.Statements.Local)[1]
local valueNode = localNode.values[1]
local typeNode = localNode.variables[1].type_

print(doc:Unparse(localNode)) -- local x: number = 1 + 2
print(LewaParser.Unparse(valueNode)) -- 1 + 2
print(doc:Unparse(typeNode)) -- number
```

### Supported node kinds

The unparser handles these groups:

- A `Block` node outputs its statement list.
- Statement kinds output one statement line.
- Type node kinds output a type expression.
- Other node kinds output an expression.
- `Statements.Error` outputs an empty string.

## Reuse a parser

`LewaParser.new(options?)` returns a parser object. Its `:Unparse(node, indentString?)` method unparses a node and uses the parser options' indent when `indentString` is nil.

```lua
local parser = LewaParser.new({ indent = "  " })
local doc = parser:Parse([[
	do
	local x = 1
	end
]])

print(parser:Unparse(doc.root))
-- do
--   local x = 1
-- end

print(parser:Unparse(doc:Find(LewaParser.Enums.Statements.Local)[1]))
-- local x = 1
```

The parser method takes a node. If you pass `nil`, it returns an empty string.

## Edit a node, then unparse

You can change fields on a node and unparse it. Keep the node structure valid for the node kind.

```lua
local E = LewaParser.Enums
local doc = LewaParser.Parse("local x = 1")
local localNode = doc:Find(E.Statements.Local)[1]

localNode.names[1] = "total"
localNode.values[1].raw = "42"
print(LewaParser.Unparse(localNode)) -- local total = 42
```

Literal nodes such as numbers and strings use `raw` for their text when it is present. Set `raw` to change the text of a literal node. You can also replace the node with a new node table.

:::note
This creates new text from the tree. It does not change `doc.source`. To keep the new text, store the string.
:::

## Canonical formatting

The unparser normalizes spacing and layout. Examples:

```lua
local doc = LewaParser.Parse([[
	local x:number=1
	return x+2
]])
print(doc:Unparse())
-- local x: number = 1
-- return x + 2
```

It keeps parentheses that change precedence:

```lua
local doc = LewaParser.Parse("local x = (a + b) * c")
print(doc:Unparse()) -- local x = (a + b) * c
```

It writes unary power expressions without extra parentheses:

```lua
local doc = LewaParser.Parse("local x = -y ^ 2")
print(doc:Unparse()) -- local x = -y ^ 2
```

It keeps type casts and type annotations:

```lua
local doc = LewaParser.Parse("local x = a :: number")
print(doc:Unparse()) -- local x = a :: number
```

## Roundtrip check

A good way to check output is to parse it again. The output should parse with no errors and stay stable on a second unparse.

```lua
local source = [[
	local function sum(list: { number }): number
		local total = 0
		for _, value in ipairs(list) do
			total += value
		end
		return total
	end
]]

local first = LewaParser.Parse(source)
local text = first:Unparse()
local second = LewaParser.Parse(text)

print(second.ok) -- true
print(second:Unparse() == text) -- true
```

## Comments and formatting

:::caution
The unparser does not write comments. Comments live in `doc.comments`, but they are not attached to tree nodes. It also does not keep blank lines or unusual spacing.
:::

If you parse and unparse a file with comments, the output has no comments:

```lua
local doc = LewaParser.Parse([[
	-- header
	local x = 1
	print(x)
]])
print(doc:Unparse())
-- local x = 1
-- print(x)
```

For comment-preserving changes, use [edits](./edits.md) on the original source:

```lua
local E = LewaParser.Enums
local doc = LewaParser.Parse([[
	-- header
	local x = 1
]])
local node = doc:Find(E.Statements.Local)[1]

print(doc:Apply({ doc:Replace(node, "local x = 2") }))
--	-- header
--	local x = 2
```

## Generated API page

The [Unparser API](/api/Unparser) page lists the Unparser module functions generated from source comments. In normal code, use `LewaParser.Unparse` or `doc:Unparse`.

## Next steps

- [Edits](./edits.md): change source text by byte range.
- [Nodes](./nodes.md): inspect fields that the unparser reads.
- [Unparser API](/api/Unparser): generated signatures.
