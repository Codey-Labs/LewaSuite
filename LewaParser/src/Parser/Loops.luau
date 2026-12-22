-- Numeric and generic for loops.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Scopes = require(script.Parent.Scopes)
local Cst = require(script.Parent.Cst)
local Expressions = require(script.Parent.Expressions)

local Loops = {}

local function parseBinding(p: Types.ParserState): (Types.Node?, Types.Token?)
	local colonTok = Cursor.eat(p, T.Colon)
	if not colonTok then
		return nil, nil
	end
	return p.ops.parseType(p), colonTok
end

local function addColonPosition(list: { Types.Position }?, tok: Types.Token?): { Types.Position }?
	if not tok then
		return list
	end
	local positions = list
	if not positions then
		positions = {}
	end
	positions[#positions + 1] = Cst.position(tok)
	return positions
end

function Loops.parseFor(p: Types.ParserState): Types.Node
	local startTok = Cursor.expect(p, T.For, "'for'")
	local firstTok = Cursor.expect(p, T.Name, "loop variable name")
	local firstType, firstColonTok = parseBinding(p)

	if Cursor.at(p, T.Eq) then
		-- Numeric for: for i: number = start, limit, step do ... end
		local equalsTok = Cursor.advance(p)
		local startValue = p.ops.parseExpr(p, 0)
		local comma1 = Cursor.expect(p, T.Comma, "',' between loop start and limit")
		local limit = p.ops.parseExpr(p, 0)
		local step = nil
		local comma2: Types.Token? = nil
		if Cursor.at(p, T.Comma) then
			comma2 = Cursor.advance(p)
			step = p.ops.parseExpr(p, 0)
		end
		local doTok = Cursor.expect(p, T.Do, "'do' after for range")
		Scopes.push(p)
		p.loopDepth += 1
		local variable = Scopes.declareToken(p, firstTok.value, E.VariableKinds.LoopVariable, firstTok, firstType)
		local ok, bodyOrError = pcall(p.ops.parseBlock, p)
		p.loopDepth -= 1
		if not ok then
			Scopes.pop(p)
			error(bodyOrError, 0)
		end
		local body = bodyOrError :: Types.Node
		local endTok = Cursor.expect(p, T.End, "'end' to close for loop")
		Scopes.pop(p)
		local node = Factory.node(p, E.Statements.For, startTok, {
			name = firstTok.value,
			variable = variable,
			start = startValue,
			limit = limit,
			step = step,
			body = body,
		})
		variable.declaration = node
		if p.storeCstData then
			Cst.setPosition(p, node, "equalsPosition", equalsTok)
			Cst.setPosition(p, node, "doPosition", doTok)
			Cst.setPosition(p, node, "endPosition", endTok)
			local cst = node.cst or {}
			node.cst = cst
			local commas: { Types.Position } = { Cst.position(comma1) }
			if comma2 then
				commas[#commas + 1] = Cst.position(comma2)
			end
			cst.commaPositions = commas
			cst.colonPositions = addColonPosition(nil, firstColonTok) or {}
		end
		return node
	end

	-- Generic for: for k: K, v: V in exprlist do ... end
	local storeCst = p.storeCstData
	local nameToks: { Types.Token } = { firstTok }
	local typeNodes: { Types.Node? }? = if firstType then { firstType } else nil
	local colonPositions: { Types.Position }? = nil
	if storeCst then
		colonPositions = addColonPosition(nil, firstColonTok)
	end
	local nameCommas: { Types.Position }? = nil
	while Cursor.at(p, T.Comma) do
		local commaTok = Cursor.advance(p)
		if storeCst then
			local list = nameCommas
			if not list then
				list = {}
				nameCommas = list
			end
			list[#list + 1] = Cst.position(commaTok)
		end
		local nameTok = Cursor.expect(p, T.Name, "loop variable name")
		nameToks[#nameToks + 1] = nameTok
		local typeNode, colonTok = parseBinding(p)
		if storeCst then
			colonPositions = addColonPosition(colonPositions, colonTok)
		end
		if typeNode then
			local list = typeNodes
			if not list then
				list = {}
				typeNodes = list
			end
			list[#nameToks] = typeNode
		end
	end
	local inTok = Cursor.expect(p, T.In, "'in' in generic for loop")
	if not Cursor.canStartExpression(p.tokens[p.pos].kind, p) then
		Factory.fail(p, "expected expression after 'in'", p.tokens[p.pos])
	end
	local iterators: { Types.Node }
	local iteratorCommas: { Types.Position }? = nil
	if storeCst then
		iterators, iteratorCommas = Expressions.parseExprListWithCst(p)
	else
		iterators = Expressions.parseExprList(p)
	end
	local doTok = Cursor.expect(p, T.Do, "'do' after for iterators")
	Scopes.push(p)
	p.loopDepth += 1
	local variables: { Types.Variable } = {}
	local names: { string } = {}
	for i = 1, #nameToks do
		local tok = nameToks[i]
		local name = tok.value :: string
		names[i] = name
		variables[i] = Scopes.declareToken(p, name, E.VariableKinds.LoopVariable, tok, if typeNodes then typeNodes[i] else nil)
	end
	local ok, bodyOrError = pcall(p.ops.parseBlock, p)
	p.loopDepth -= 1
	if not ok then
		Scopes.pop(p)
		error(bodyOrError, 0)
	end
	local body = bodyOrError :: Types.Node
	local endTok = Cursor.expect(p, T.End, "'end' to close for loop")
	Scopes.pop(p)
	local node = Factory.node(p, E.Statements.ForIn, startTok, {
		names = names,
		variables = variables,
		iterators = iterators,
		body = body,
	})
	for i = 1, #variables do
		variables[i].declaration = node
	end
	if storeCst then
		Cst.setPosition(p, node, "inPosition", inTok)
		Cst.setPosition(p, node, "doPosition", doTok)
		Cst.setPosition(p, node, "endPosition", endTok)
		local cst = node.cst or {}
		node.cst = cst
		local commaPositions: { Types.Position } = {}
		local nameCommaList = nameCommas or {}
		for i = 1, #nameCommaList do
			commaPositions[#commaPositions + 1] = nameCommaList[i]
		end
		local iteratorCommaList = iteratorCommas or {}
		for i = 1, #iteratorCommaList do
			commaPositions[#commaPositions + 1] = iteratorCommaList[i]
		end
		cst.commaPositions = commaPositions
		cst.colonPositions = colonPositions or {}
	end
	return node
end

return Loops
