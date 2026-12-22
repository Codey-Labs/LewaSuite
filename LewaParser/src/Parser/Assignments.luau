-- Assignment, compound assignment, and expression statements.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Scopes = require(script.Parent.Scopes)
local Cst = require(script.Parent.Cst)
local Expressions = require(script.Parent.Expressions)

local Assignments = {}

local compoundOps: { [number]: Types.Symbol } = {
	[T.PlusEq] = E.BinaryOps.Add,
	[T.MinusEq] = E.BinaryOps.Sub,
	[T.StarEq] = E.BinaryOps.Mul,
	[T.SlashEq] = E.BinaryOps.Div,
	[T.DoubleSlashEq] = E.BinaryOps.IntDiv,
	[T.PercentEq] = E.BinaryOps.Mod,
	[T.CaretEq] = E.BinaryOps.Pow,
	[T.DotDotEq] = E.BinaryOps.Concat,
}

Assignments.compoundOps = compoundOps

local function isValidTarget(node: Types.Node): boolean
	local k = node.kind
	return k == E.Expressions.Local
		or k == E.Expressions.Global
		or k == E.Expressions.Field
		or k == E.Expressions.Index
end

local function markTarget(node: Types.Node, isCompound: boolean)
	if node.kind == E.Expressions.Local then
		Scopes.markWrite(node, isCompound)
	else
		node.isWrite = true
		if isCompound then
			node.isRead = true
		end
	end
end

function Assignments.parseExprStatement(p: Types.ParserState): Types.Node
	local startTok = Cursor.cur(p)
	local first = p.ops.parseExpr(p, 0)
	local k = p.tokens[p.pos].kind

	if k == T.Comma or k == T.Eq then
		local targets = { first }
		local targetCommas: { Types.Position }? = nil
		while p.tokens[p.pos].kind == T.Comma do
			local commaTok = p.tokens[p.pos]
			p.prev = commaTok
			p.pos += 1
			if p.storeCstData then
				local list = targetCommas
				if not list then
					list = {}
					targetCommas = list
				end
				list[#list + 1] = Cst.position(commaTok)
			end
			targets[#targets + 1] = p.ops.parseExpr(p, 0)
		end
		local equalsTok = Cursor.expect(p, T.Eq, "'=' in assignment")
		for i = 1, #targets do
			if not isValidTarget(targets[i]) then
				Factory.fail(p, "cannot assign to this expression", Cursor.cur(p))
			end
		end
		for i = 1, #targets do
			markTarget(targets[i], false)
		end
		if not Cursor.canStartExpression(p.tokens[p.pos].kind, p) then
			Factory.fail(p, "expected expression after '='", p.tokens[p.pos])
		end
		local storeCst = p.storeCstData
		local values: { Types.Node }
		local valueCommas: { Types.Position }? = nil
		if storeCst then
			values, valueCommas = Expressions.parseExprListWithCst(p)
		else
			values = Expressions.parseExprList(p)
		end
		local node = Factory.node(p, E.Statements.Assign, startTok, {
			targets = targets,
			values = values,
		})
		if storeCst then
			Cst.setPosition(p, node, "equalsPosition", equalsTok)
			local cst = node.cst or {}
			node.cst = cst
			local commas: { Types.Position } = {}
			local targetCommaList = targetCommas or {}
			for i = 1, #targetCommaList do
				commas[#commas + 1] = targetCommaList[i]
			end
			local valueCommaList = valueCommas or {}
			for i = 1, #valueCommaList do
				commas[#commas + 1] = valueCommaList[i]
			end
			cst.commaPositions = commas
		end
		return node
	elseif compoundOps[k] then
		local op = compoundOps[k]
		local opTok = Cursor.advance(p)
		if not isValidTarget(first) then
			Factory.fail(p, "cannot assign to this expression", Cursor.cur(p))
		end
		markTarget(first, true)
		local value = p.ops.parseExpr(p, 0)
		local node = Factory.node(p, E.Statements.CompoundAssign, startTok, {
			target = first,
			op = op,
			value = value,
		})
		if p.storeCstData then
			Cst.setPosition(p, node, "opPosition", opTok)
		end
		return node
	end

	if first.kind ~= E.Expressions.Call then
		Factory.fail(p, "expected assignment or function call", Cursor.cur(p))
	end
	local node = Factory.node(p, E.Statements.ExprStatement, startTok, {
		expression = first,
	})
	return node
end

return Assignments
