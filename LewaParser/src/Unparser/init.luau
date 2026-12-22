-- Turns syntax trees back into Luau source. Comments and original whitespace
-- are not preserved; use node ranges with the original source when needed.
local Shared = require(script.Parent.Types)
local E: Shared.EnumsTable = require(script.Parent.Enums)
local Expressions = require(script.Expressions)
local Statements = require(script.Statements)
local Types = require(script.Types)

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
