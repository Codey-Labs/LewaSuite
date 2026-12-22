-- If-then-else expression: if cond then a elseif cond then b else c.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)

local IfExpression = {}

-- Enters a condition's scope (if any), parses one expression, and leaves it.
local function parseScopedValue(p: Types.ParserState, scope: Types.ConditionScope): Types.Node
	if not scope.enterScope then
		return p.ops.parseExpr(p, 0)
	end
	scope.enterScope(p)
	local ok, result = pcall(p.ops.parseExpr, p, 0)
	if scope.leaveScope then
		scope.leaveScope(p)
	end
	if not ok then
		error(result, 0)
	end
	return result :: Types.Node
end

function IfExpression.parse(p: Types.ParserState): Types.Node
	local startTok = Cursor.expect(p, T.If, "'if'")
	local ifScope = p.ops.parseCondition(p, "ifExpression")
	local condition = ifScope.node
	Cursor.expect(p, T.Then, "'then' after if condition")
	local thenValue = parseScopedValue(p, ifScope)
	local elseIfs = {}
	while Cursor.at(p, T.Elseif) do
		local elseifTok = Cursor.advance(p)
		local elseifScope = p.ops.parseCondition(p, "elseifExpression")
		local c = elseifScope.node
		Cursor.expect(p, T.Then, "'then' after elseif condition")
		local v = parseScopedValue(p, elseifScope)
		elseIfs[#elseIfs + 1] = {
			condition = c,
			value = v,
			location = {
				begin = { line = elseifTok.line, column = elseifTok.column },
				end_ = { line = p.prev.endLine, column = p.prev.endColumn },
			},
		}
	end
	local elseValue = nil
	if Cursor.eat(p, T.Else) then
		elseValue = p.ops.parseExpr(p, 0)
	else
		Factory.fail(p, "expected 'else' in if expression", Cursor.cur(p))
	end
	return Factory.node(p, E.Expressions.IfElse, startTok, {
		condition = condition,
		thenValue = thenValue,
		elseIfs = elseIfs,
		elseValue = elseValue,
	})
end

return IfExpression
