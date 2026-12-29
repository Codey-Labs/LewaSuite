-- Turns syntax trees back into Luau source. Comments and original whitespace
-- are not preserved; use node ranges with the original source when needed.
local Shared = require(script.Parent.Types)
local E: Shared.EnumsTable = require(script.Parent.Enums)
local Expressions = require(script.Expressions)
local Statements = require(script.Statements)
local Types = require(script.Types)

--[=[
	Turns syntax trees back into Luau source text. Comments and original
	whitespace are not preserved. Use node edits on the source when you need to
	keep the original formatting.

	```lua
	local doc = LewaParser.Parse("local   x = 1")
	print(doc:Unparse()) -- local x = 1
	```

	@class Unparser
]=]
local Unparser = {}

local typeKinds = {
	[E.Types.Name] = true,
	[E.Types.Generic] = true,
	[E.Types.Table] = true,
	[E.Types.Function] = true,
	[E.Types.Union] = true,
	[E.Types.Intersection] = true,
	[E.Types.Optional] = true,
	[E.Types.Variadic] = true,
	[E.Types.Tuple] = true,
	[E.Types.Typeof] = true,
	[E.Types.StringLiteral] = true,
	[E.Types.BoolLiteral] = true,
	[E.Types.Parentheses] = true,
}

local statementKinds = {
	[E.Statements.Local] = true,
	[E.Statements.Assign] = true,
	[E.Statements.CompoundAssign] = true,
	[E.Statements.Function] = true,
	[E.Statements.LocalFunction] = true,
	[E.Statements.If] = true,
	[E.Statements.For] = true,
	[E.Statements.ForIn] = true,
	[E.Statements.While] = true,
	[E.Statements.Repeat] = true,
	[E.Statements.Do] = true,
	[E.Statements.Return] = true,
	[E.Statements.Break] = true,
	[E.Statements.Continue] = true,
	[E.Statements.ExprStatement] = true,
	[E.Statements.TypeAlias] = true,
	[E.Statements.TypeFunction] = true,
	[E.Statements.Declare] = true,
}

--[=[
	Creates an unparser state table with an indent string. Pass it to the
	unparser functions for advanced use. In normal code, use `doc:Unparse` or
	`LewaParser.Unparse`.

	```lua
	local state = Unparser.new("  ")
	print(state.indent) -- "  "
	print(state.level) -- 0
	```

	@param indentString string? -- Indent string for nested blocks. Default is four spaces.
	@return Shared.UnparserState -- The new unparser state.
	@within Unparser
]=]
function Unparser.new(indentString: string?): Shared.UnparserState
	local u = {
		indent = indentString or "    ",
		level = 0,
		ops = {},
	} :: Shared.UnparserState
	u.ops.expr = Expressions.expr
	u.ops.type = Types.typeExpr
	u.ops.stmt = Statements.stmt
	u.ops.block = Statements.block
	u.ops.functionText = Statements.functionText
	return u
end

--[=[
	Turns a node back into Luau source. A `Block` node unparses its whole
	statement list, a statement node unparses one statement, a type node
	unparses a type expression, and other nodes unparse as expressions.
	Returns an empty string for `nil`.

	```lua
	local E = LewaParser.Enums
	local doc = LewaParser.Parse("local x = 1 + 2")
	local localNode = doc:Find(E.Statements.Local)[1]

	print(Unparser.unparse(doc.root)) -- local x = 1 + 2
	print(Unparser.unparse(localNode.values[1])) -- 1 + 2
	print(Unparser.unparse(nil)) --
	```

	@param node Shared.Node? -- Node to unparse, or `nil` for an empty string.
	@param indentString string? -- Indent string for nested blocks. Default is four spaces.
	@return string -- Luau source text, or an empty string for `nil`.
	@within Unparser
]=]
function Unparser.unparse(node: Shared.Node?, indentString: string?): string
	local u = Unparser.new(indentString)
	if not node then
		return ""
	end
	local kind = node.kind
	if kind == E.Statements.Block then
		return Statements.block(u, node, 0)
	elseif kind == E.Statements.Error then
		return ""
	elseif statementKinds[kind] then
		return Statements.stmt(u, node, 0)
	elseif typeKinds[kind] then
		return Types.typeExpr(u, node, 0)
	end
	return Expressions.expr(u, node, 0)
end

return Unparser
