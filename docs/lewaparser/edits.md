---
description: "Create edit records, apply source edits, handle apply errors, and rename variables and globals."
---

# Edits

Edits change part of a source string. They keep the rest of the file text, including comments and spacing. Use edits when you want to change one node. Use the [Unparser](./unparser.md) when you want clean source for the whole tree.

## Edit records

An edit record has three fields:

| Field | Type | Description |
| --- | --- | --- |
| `startIndex` | number | 1-based byte index of the first byte to replace. |
| `endIndex` | number | 1-based byte index of the last byte to replace, inclusive. |
| `text` | string | Replacement text. Use `""` to remove text. |

For an insertion, `startIndex` is `endIndex + 1`. The range is empty, so nothing is replaced.

```lua
print(LewaParser.Edits.replace(node, "new text"))
-- { startIndex = node.startIndex, endIndex = node.endIndex, text = "new text" }

print(LewaParser.Edits.range(1, 5, "local"))
-- { startIndex = 1, endIndex = 5, text = "local" }
```

## Create edits from a Doc

| Method | Returns | Description |
| --- | --- | --- |
| `Replace(node, text)` | edit | Replace the node text. |
| `Remove(node)` | edit | Replace the node text with `""`. |
| `InsertBefore(node, text)` | edit | Insert text before the node. |
| `InsertAfter(node, text)` | edit | Insert text after the node. |
| `FormatEdit(edit, maxLength?)` | string | Return a short `- before` / `+ after` diff. Default max length is 80. |
| `Apply(edits)` | `(source?, err?)` | Apply edits and return the new source, or `nil` and an error. |
| `Reparse(source)` | Doc | Parse new source with the same options. |

### Replace

```lua
local E = LewaParser.Enums
local doc = LewaParser.Parse([[
	local count = 1
	print(count)
]])

local localNode = doc:Find(E.Statements.Local)[1]
local edit = doc:Replace(localNode, "local count = 10")

local newSource, err = doc:Apply({ edit })
print(newSource)
--	local count = 10
--	print(count)
print(err) -- nil
```

### Remove

```lua
local doc = LewaParser.Parse([[
	local a = 1
	local b = 2
	return a
]])
local second = doc:Find(LewaParser.Enums.Statements.Local)[2]

local newSource = doc:Apply({ doc:Remove(second) })
print(newSource)
--	local a = 1

--	return a
```

### Insert before and after

```lua
local doc = LewaParser.Parse("local a = 1")
local first = doc:Find(LewaParser.Enums.Statements.Local)[1]

local newSource = doc:Apply({
	doc:InsertBefore(first, [[
-- top
]]),
	doc:InsertAfter(first, [[

return a
]]),
})

print(newSource)
-- -- top
-- local a = 1
-- return a
```

:::note
The text in these strings is inserted byte for byte. The lines start at column 0 on purpose, so the inserted text has no extra indentation.
:::

### Format a diff

```lua
local doc = LewaParser.Parse("local x = 1")
local node = doc:Find(LewaParser.Enums.Statements.Local)[1]

local edit = doc:Replace(node, "local x = 2")
print(doc:FormatEdit(edit))
-- - local x = 1
-- + local x = 2
```

`FormatEdit` cuts long before and after text to `maxLength` and adds `...`.

### Apply multiple edits

:::caution
Edits must not overlap. `Apply` sorts them by start index, then applies them from left to right.
:::

```lua
local doc = LewaParser.Parse("local a = 1")
local first = doc:Find(LewaParser.Enums.Statements.Local)[1]

local newSource, err = doc:Apply({
	doc:InsertBefore(first, [[
-- header
]]),
	doc:Replace(first, "local a = 2"),
	doc:InsertAfter(first, [[

return a
]]),
})

print(newSource)
-- -- header
-- local a = 2
-- return a
print(err) -- nil
```

### Apply errors

`Apply` returns `nil` and an error message for invalid edit sets:

```lua
local doc = LewaParser.Parse("local x = 1")
local node = doc:Find(LewaParser.Enums.Statements.Local)[1]

local overlap = {
	doc:Replace(node, "local x = 2"),
	doc:Remove(node),
}

print(doc:Apply(overlap))
-- nil edit 2 overlaps an earlier edit
```

| Problem | Message |
| --- | --- |
| Non-number range | `edit N has a non-number range` |
| Out of bounds or end before start | `edit N has an invalid range` |
| Overlap with an earlier edit | `edit N overlaps an earlier edit` |

The valid range for a source string of length `#source` is `startIndex >= 1`, `endIndex <= #source`, and `endIndex >= startIndex - 1`.

## Edit constructors

`LewaParser.Edits` provides the same constructors without needing a Doc:

| Function | Description |
| --- | --- |
| `replace(node, text)` | Replace a node range. |
| `remove(node)` | Remove a node range. |
| `insertBefore(node, text)` | Insert before a node. |
| `insertAfter(node, text)` | Insert after a node. |
| `range(startIndex, endIndex, text)` | Edit any byte range. |
| `format(edit, source, maxLength?)` | Format one edit as a diff. |

```lua
local E = LewaParser.Enums
local doc = LewaParser.Parse("local x = 1")
local nameRange = doc.variables[1].nameRange

local edit = LewaParser.Edits.range(nameRange[1], nameRange[2], "total")
print(doc:Apply({ edit })) -- local total = 1
```

## Rename helpers

### Rename a local variable

`doc:RenameVariable(variable, newName)` returns edits for the declaration name and every reference. It also handles extra name ranges and typed declarations.

```lua
local doc = LewaParser.Parse([[
	local count: number = 1
	local function helper(n: number)
		return n + count
	end
	local other = count
	return helper(other)
]])

local variable = doc.variables[1]
local edits = doc:RenameVariable(variable, "total")
local source, err = doc:Apply(edits)

print(source)
--	local total: number = 1
--	local function helper(n: number)
--		return n + total
--	end
--	local other = total
--	return helper(other)
print(err) -- nil
```

### Rename a global

`doc:RenameGlobal(oldName, newName)` returns edits for global reads, global writes, and function declarations with that name.

```lua
local doc = LewaParser.Parse([[
	counter = 0
	counter += 1
	function counterFn()
		return counter
	end
	print(counter, counterFn())
]])

local edits = doc:RenameGlobal("counter", "total")
print(doc:Apply(edits))
--	total = 0
--	total += 1
--	function counterFn()
--		return total
--	end
--	print(total, counterFn())
```

```lua
local doc = LewaParser.Parse([[
	function oldName() end
	return oldName
]])
local source = doc:Apply(doc:RenameGlobal("oldName", "newName"))
print(source)
--	function newName() end
--	return newName
```

## Reparse after edits

After `Apply`, call `Reparse` when you want a new Doc for analysis or another edit pass.

```lua
local doc = LewaParser.Parse([[
	local count = 1
	print(count)
]])
local variable = doc.variables[1]

local source = doc:Apply(doc:RenameVariable(variable, "total"))
local nextDoc = doc:Reparse(source)

print(nextDoc.ok) -- true
print(nextDoc.variables[1].name) -- total
print(#nextDoc:UnusedVariables()) -- 0
```

## Edits vs Unparser

| Need | Use |
| --- | --- |
| Change one node and keep comments and spacing | Edits |
| New source from a changed node tree | `doc:Unparse(node)` or `LewaParser.Unparse(node)` |
| Clean output for the whole file | `doc:Unparse()` |

See [Unparser](./unparser.md).

## Next steps

- [Unparser](./unparser.md): rebuild source from trees.
- [Analysis](./analysis.md): inspect changes with analysis methods.
- [Doc API](/api/Doc): generated method list.
