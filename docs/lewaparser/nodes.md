---
description: "Reference for Luau syntax node kinds, fields, variable records, and traversal order."
---

# Nodes

Every syntax item in a `Doc` is a node table. Nodes have a `kind`, source ranges, a location, and fields for their children and values.

## Common node fields

Every node has these fields:

| Field | Type | Description |
| --- | --- | --- |
| `kind` | symbol | Node kind from `LewaParser.Enums`. |
| `startIndex` | number | 1-based byte index of the first byte. |
| `endIndex` | number | 1-based byte index of the last byte, inclusive. |
| `location` | location | `{ begin = { line, column }, end_ = { line, column } }` with 0-based line and column. |

Many nodes also have optional values such as `name`, `names`, `value`, `raw`, `op`, `message`, `variable`, `type_`, and child fields. A missing field means the node has no such child.

The parser walks children in a fixed order. `Walk`, `Find`, and the unparser use this order, so results are stable.

## Statements

### Statement fields

| Kind | Main fields |
| --- | --- |
| `Statements.Block` | `statements` (array of nodes) |
| `Statements.Local` | `names`, `variables`, `values`, `isConst`, `exported` |
| `Statements.Assign` | `targets`, `values` |
| `Statements.CompoundAssign` | `target`, `op`, `value` |
| `Statements.Function` | `name`, `func`, `isMethod`, `exported`, `firstSegmentRange` |
| `Statements.LocalFunction` | `name`, `func`, `variable`, `isConst`, `exported` |
| `Statements.If` | `condition`, `thenBlock`, `elseIfs`, `elseBlock` |
| `Statements.For` | `variable`, `start`, `limit`, `step`, `body` |
| `Statements.ForIn` | `variables`, `iterators`, `body` |
| `Statements.While` | `condition`, `body` |
| `Statements.Repeat` | `body`, `condition` |
| `Statements.Do` | `body` |
| `Statements.Return` | `values` |
| `Statements.Break` | no child fields |
| `Statements.Continue` | no child fields |
| `Statements.ExprStatement` | `expression` |
| `Statements.TypeAlias` | `name`, `generics`, `type_` |
| `Statements.TypeFunction` | `name`, `parameters`, `isVararg`, `body`, `exported` |
| `Statements.Declare` | `name`, `isFunction`, `generics`, `parameters`, `isVararg`, `type_` |
| `Statements.Error` | `message`, `statements` (partial nodes) |

An `elseIfs` entry is `{ condition = node, block = node }`.

For `Declare`, `type_` holds the value type when `isFunction` is `false`, and the return type when `isFunction` is `true`. `parameters` is present for function declarations.

### Example: inspect a function statement

```lua
local E = LewaParser.Enums
local doc = LewaParser.Parse([[
	local function greet(name: string): string
		return "Hi " .. name
	end
]])

local fn = doc:Find(E.Statements.LocalFunction)[1]

print(fn.name) -- greet
print(fn.variable.name) -- greet
print(fn.func.kind == E.Expressions.Function) -- true
print(#fn.func.parameters) -- 1
print(fn.func.parameters[1].name) -- name
print(fn.func.returnType.name) -- string
print(fn.func.body.kind == E.Statements.Block) -- true
```

## Expressions

### Expression fields

| Kind | Main fields |
| --- | --- |
| `Expressions.Number` | `value`, `raw`, `parseResult` |
| `Expressions.Integer` | `low`, `high`, `raw`, `parseResult` |
| `Expressions.String` | `value`, `raw`, `quoteStyle` |
| `Expressions.Bool` | `value` |
| `Expressions.Nil` | no value |
| `Expressions.InterpolatedString` | `segments` (array of string part nodes) |
| `Expressions.Local` | `name`, `variable`, `isRead`, `isWrite` |
| `Expressions.Global` | `name`, `isRead`, `isWrite` |
| `Expressions.Call` | `callee`, `method`, `args` |
| `Expressions.Function` | `parameters`, `vararg`, `returnType`, `body`, `generics`, `displayName`, `selfVariable` |
| `Expressions.Table` | `items` |
| `Expressions.Binary` | `op`, `left`, `right` |
| `Expressions.Unary` | `op`, `operand` |
| `Expressions.Parentheses` | `expression` |
| `Expressions.IfElse` | `condition`, `thenValue`, `elseIfs`, `elseValue` |
| `Expressions.ConditionalBinding` | `name`, `isConst`, `keyword`, `type_`, `value`, `variable` |
| `Expressions.TypeCast` | `expression`, `type_` |
| `Expressions.Field` | `object`, `name` |
| `Expressions.Index` | `object`, `index` |
| `Expressions.Varargs` | no child fields |
| `Expressions.Error` | `message` |

An `IfElse` `elseIfs` entry is `{ condition = node, value = node }`.

For a method call, `Call.method` is the method name string and `Call.callee` is the object expression. The parser also stores the call as a normal call suffix. Use `Call.args` for the argument list.

```lua
local E = LewaParser.Enums
local doc = LewaParser.Parse([[
	local result = greet("Lewa")
	obj:run(1, 2)
]])

for _, call in ipairs(doc:Find(E.Expressions.Call)) do
	print(doc:Text(call), call.method, #call.args)
end
-- greet("Lewa") nil 1
-- obj:run(1, 2) run 2
```

### Number results

Number nodes have `parseResult`. Common values are `"Ok"`, `"Imprecise"`, `"HexOverflow"`, `"BinOverflow"`, and `"Malformed"`.

Integer literals need `integerLiterals = true`. They produce `Expressions.Integer` nodes with `low` and `high` 32-bit parts.

```lua
local E = LewaParser.Enums
local doc = LewaParser.Parse("return 1, 9007199254740993, 123i", {
	integerLiterals = true,
})

for _, node in ipairs(doc:Find({ E.Expressions.Number, E.Expressions.Integer })) do
	print(node.kind == E.Expressions.Integer, node.parseResult)
end
```

### Tables

| Table item kind | Fields |
| --- | --- |
| `TableItems.Value` | `value` |
| `TableItems.NameKey` | `name`, `value` |
| `TableItems.Key` | `key`, `value` |

```lua
local E = LewaParser.Enums
local doc = LewaParser.Parse("local t = { a = 1, [k] = 2, 3 }")
local tableNode = doc:Find(E.Expressions.Table)[1]

for _, item in ipairs(tableNode.items) do
	print(tostring(item.kind), item.name, doc:Text(item))
end
-- Symbol("TableItems.NameKey") a a = 1
-- Symbol("TableItems.Key") nil [k] = 2
-- Symbol("TableItems.Value") nil 3
```

## Type nodes

| Type node kind | Fields |
| --- | --- |
| `Types.Name` | `name` |
| `Types.Generic` | `base`, `arguments` |
| `Types.Table` | `fields` |
| `Types.Function` | `generics`, `parameters` (type parameter nodes), `returns` (one type node) |
| `Types.Union` | `left`, `right` |
| `Types.Intersection` | `left`, `right` |
| `Types.Optional` | `type_` |
| `Types.Variadic` | `type_` |
| `Types.Tuple` | `items` |
| `Types.Typeof` | `expression` |
| `Types.StringLiteral` | `value` |
| `Types.BoolLiteral` | `value` |
| `Types.Parentheses` | `type_` |
| `Types.Error` | `message` |

Type nodes are part of the same tree. `Walk`, `Find`, and `Parent` include them.

```lua
local E = LewaParser.Enums
local doc = LewaParser.Parse("local x: { n: number } = { n = 1 }")

local nameNodes = doc:Find(E.Types.Name)
for _, node in ipairs(nameNodes) do
	print(node.name) -- number
end

local tableType = doc:Find(E.Types.Table)[1]
local field = tableType.fields[1]
print(field.kind == E.TypeFields.Property) -- true
print(field.name, field.type_.name) -- n number
```

### Type table fields

| Kind | Fields |
| --- | --- |
| `TypeFields.Property` | `name`, `type_` |
| `TypeFields.Key` | `key`, `value` |
| `TypeFields.Value` | `type_` |

### Type parameters

| Kind | Fields |
| --- | --- |
| `TypeParams.Parameter` | `name`, `type_`, `isVararg` |
| `TypeParams.Type` | `name`, `type_` |
| `TypeParams.Pack` | `name`, `type_` |
| `TypeParams.Variadic` | `name`, `type_` |

### String parts

An interpolated string has `segments`. A text segment has kind `StringParts.Text` and a `value` field. An expression segment has kind `StringParts.Expression` and an `expression` field.

## Variable records

`doc.variables` holds one record for each local binding. Variable references also appear on `Expressions.Local` nodes as `node.variable`.

| Field | Type | Description |
| --- | --- | --- |
| `id` | number | Unique id within the document. |
| `name` | string | Variable name. |
| `kind` | symbol | One of `Enums.VariableKinds`: `Local`, `Const`, `Parameter`, `LocalFunction`, `LoopVariable`, `Self`. |
| `reads` | number | Number of reads. |
| `writes` | number | Number of writes after the declaration. |
| `references` | array of nodes | Reference nodes. |
| `scopeDepth` | number | Scope depth where the variable was declared. |
| `location` | location? | Declaration location. |
| `nameRange` | `{ number }`? | Byte range for the name token. |
| `shadows` | variable? | The outer variable hidden by this declaration. |
| `functionDepth` | number? | Function nesting depth. |
| `loopDepth` | number? | Loop nesting depth. |
| `captured` | boolean? | `true` when a closure captures the variable. |
| `declaration` | node? | Declaration node. |
| `type_` | node? | Explicit type annotation node. |
| `constant` | boolean? | `true` for `const` bindings. |
| `constWrites` | number? | Write count for a `const` binding. |
| `exported` | boolean? | `true` when the binding is exported. |
| `extraNameRanges` | array? | Extra name ranges for multi-name declarations. |
| `implicit` | boolean? | `true` for synthetic bindings, such as `self` or fragment locals. |

```lua
local doc = LewaParser.Parse([[
	local total = 0
	total += 1
	return total
]])

local total = doc.variables[1]
print(total.name) -- total
print(total.reads, total.writes) -- 2 1
print(total.kind == LewaParser.Enums.VariableKinds.Local) -- true
```

## Traversal order

`Walk` visits a node, then its children in this order:

- `Block`: statements.
- `Local`: variables then values (type annotations are visited through variables before values).
- `Function` and `LocalFunction`: the function node.
- `If`: condition, then block, each else-if condition and block, else block.
- `For`: variable type, start, limit, step, body.
- `ForIn`: variable types, iterators, body.
- `Call`: callee, then arguments.
- `Function` expression: generics, parameters, vararg, return type, body.
- `Table`: items in source order.
- `Binary`: left, right. `Unary`: operand. `Parentheses`: expression.
- `Field`: object. `Index`: object, index.
- `TypeAlias`: generics, then type.
- `Declare`: generics, parameter types, then return type or value type.
- `TypeFunction`: body.
- Type nodes: base and arguments; fields; parameters and return type; union and intersection sides; inner type; items; expression.

You can inspect children by their fields directly or use `Walk`.

## Node safety

:::caution
Do not assume that optional fields exist on every node. Check the kind first, then read its fields.
:::

```lua
local node = doc:Find(LewaParser.Enums.Expressions.Call)[1]
if node and node.callee and node.callee.kind == LewaParser.Enums.Expressions.Global then
	print(node.callee.name)
end
```

:::note
When you change nodes by hand, fields may no longer match the source text. The unparser builds text from the node fields, so call `doc:Unparse(node)` or `LewaParser.Unparse(node)` after node edits.
:::

## Next steps

- [Documents](./documents.md): find and walk nodes.
- [Edits](./edits.md): change source text by byte range.
- [Unparser](./unparser.md): turn changed nodes into source text.
- [Reference](./reference.md): enum values and type fields.
