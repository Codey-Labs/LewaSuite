--!native
--!optimize 2
-- If statements, while, repeat, do, return, break, and continue.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Scopes = require(script.Parent.Scopes)
local Cst = require(script.Parent.Cst)
local Expressions = require(script.Parent.Expressions)

local ControlFlow = {}

-- Enters a condition's scope (if any), parses a block, and leaves the scope.
local function parseScopedBlock(p: Types.ParserState, scope: Types.ConditionScope): Types.Node
	if not scope.enterScope then
		return p.ops.parseBlock(p)
	end
	scope.enterScope(p)
	local ok, result = pcall(p.ops.parseBlock, p)
	if scope.leaveScope then
		scope.leaveScope(p)
	end
	if not ok then
		error(result, 0)
	end
	return result :: Types.Node
end

-- Loop body: tracks loopDepth so locals and references know the loop stack.
local function parseLoopBlock(p: Types.ParserState, scope: Types.ConditionScope?): Types.Node
	if not scope or not scope.enterScope then
		p.loopDepth += 1
		local result = p.ops.parseBlock(p)
		p.loopDepth -= 1
		return result
	end
	scope.enterScope(p)
	p.loopDepth += 1
	local ok, result = pcall(p.ops.parseBlock, p)
	p.loopDepth -= 1
	if scope.leaveScope then
		scope.leaveScope(p)
	end
	if not ok then
		error(result, 0)
	end
	return result :: Types.Node
end

function ControlFlow.parseIfStatement(p: Types.ParserState): Types.Node
	local startTok = Cursor.expect(p, T.If, "'if'")
	local ifScope = p.ops.parseCondition(p, "if")
	local condition = ifScope.node
	local thenTok = Cursor.expect(p, T.Then, "'then' after if condition")
	local thenBlock = parseScopedBlock(p, ifScope)
	local elseIfs = {}
	local storeCst = p.storeCstData
	local thenPositions: { Types.Position }? = if storeCst then { Cst.position(thenTok) } else nil
	while Cursor.at(p, T.Elseif) do
		local elseifTok = Cursor.advance(p)
		local elseifScope = p.ops.parseCondition(p, "elseif")
		local c = elseifScope.node
		local elseifThenTok = Cursor.expect(p, T.Then, "'then' after elseif condition")
		if thenPositions then
			thenPositions[#thenPositions + 1] = Cst.position(elseifThenTok)
		end
		local block = parseScopedBlock(p, elseifScope)
		elseIfs[#elseIfs + 1] = {
			condition = c,
			block = block,
			location = {
				begin = { line = elseifTok.line, column = elseifTok.column },
				end_ = { line = p.prev.endLine, column = p.prev.endColumn },
			},
		}
	end
	local elseBlock = nil
	local elseTok: Types.Token? = nil
	if Cursor.at(p, T.Else) then
		elseTok = Cursor.advance(p)
		elseBlock = p.ops.parseBlock(p)
	end
	local endTok = Cursor.expect(p, T.End, "'end' to close if statement")
	local node = Factory.node(p, E.Statements.If, startTok, {
		condition = condition,
		thenBlock = thenBlock,
		elseIfs = elseIfs,
		elseBlock = elseBlock,
	})
	if storeCst then
		Cst.setPosition(p, node, "elsePosition", elseTok)
		Cst.setPosition(p, node, "endPosition", endTok)
		local cst = node.cst or {}
		node.cst = cst
		cst.thenPositions = thenPositions or {}
	end
	return node
end

function ControlFlow.parseWhile(p: Types.ParserState): Types.Node
	local startTok = Cursor.expect(p, T.While, "'while'")
	local whileScope = p.ops.parseCondition(p, "while")
	local condition = whileScope.node
	local doTok = Cursor.expect(p, T.Do, "'do' after while condition")
	local body = parseLoopBlock(p, whileScope)
	local endTok = Cursor.expect(p, T.End, "'end' to close while loop")
	local node = Factory.node(p, E.Statements.While, startTok, {
		condition = condition,
		body = body,
	})
	if p.storeCstData then
		Cst.setPosition(p, node, "doPosition", doTok)
		Cst.setPosition(p, node, "endPosition", endTok)
	end
	return node
end

function ControlFlow.parseRepeat(p: Types.ParserState): Types.Node
	local startTok = Cursor.expect(p, T.Repeat, "'repeat'")
	-- Locals declared in the body are visible in the until condition.
	Scopes.push(p)
	p.loopDepth += 1
	local ok, bodyOrError = pcall(p.ops.parseBlockNoScope, p)
	if not ok then
		p.loopDepth -= 1
		Scopes.pop(p)
		error(bodyOrError, 0)
	end
	local body = bodyOrError :: Types.Node
	local untilTok = Cursor.expect(p, T.Until, "'until' to close repeat loop")
	local ok2, condOrError = pcall(Expressions.parseExpr, p, 0)
	p.loopDepth -= 1
	Scopes.pop(p)
	if not ok2 then
		error(condOrError, 0)
	end
	local condition = condOrError :: Types.Node
	local node = Factory.node(p, E.Statements.Repeat, startTok, {
		body = body,
		condition = condition,
	})
	if p.storeCstData then
		Cst.setPosition(p, node, "untilPosition", untilTok)
	end
	return node
end

function ControlFlow.parseDo(p: Types.ParserState): Types.Node
	local startTok = Cursor.expect(p, T.Do, "'do'")
	local body = p.ops.parseBlock(p)
	local endTok = Cursor.expect(p, T.End, "'end' to close do block")
	local node = Factory.node(p, E.Statements.Do, startTok, { body = body })
	if p.storeCstData then
		Cst.setPosition(p, node, "endPosition", endTok)
	end
	return node
end

function ControlFlow.parseReturn(p: Types.ParserState): Types.Node
	local startTok = Cursor.expect(p, T.Return, "'return'")
	local values = {}
	local valueCommas: { Types.Position }? = nil
	local nextTok = p.tokens[p.pos]
	if nextTok.line == startTok.endLine and Cursor.canStartExpression(nextTok.kind, p) then
		if p.storeCstData then
			values, valueCommas = Expressions.parseExprListWithCst(p)
		else
			values = Expressions.parseExprList(p)
		end
	end
	local node = Factory.node(p, E.Statements.Return, startTok, { values = values })
	if p.functionDepth == 0 then
		if p.hasValueExport then
			Factory.recordError(p, "Exporting values is not compatible with top-level return (export/return conflict)", startTok)
		end
		p.hasModuleReturn = true
	end
	if p.storeCstData then
		Cst.setPosition(p, node, "keywordPosition", startTok)
		local cst = node.cst or {}
		node.cst = cst
		cst.commaPositions = valueCommas or {}
	end
	return node
end

return ControlFlow
