--!native
--!optimize 2
-- Prefix expressions: literals, names, parentheses, tables, function
-- expressions, if-expressions, and interpolated strings.
local Types = require(script.Parent.Parent.Types)
local T: Types.TokenKindTable = require(script.Parent.Parent.Lexer.TokenKinds)
local E: Types.EnumsTable = require(script.Parent.Parent.Enums)
local Factory = require(script.Parent.Factory)
local Cursor = require(script.Parent.Cursor)
local Scopes = require(script.Parent.Scopes)
local Cst = require(script.Parent.Cst)

local ExpressionPrefix = {}

function ExpressionPrefix.parsePrefix(p: Types.ParserState): Types.Node
	local tok = p.tokens[p.pos]
	local k = tok.kind
	local expr

	if k == T.Number then
		p.prev = tok
		p.pos += 1
		if tok.isInteger then
			expr = Factory.node(p, E.Expressions.Integer, tok, {
				low = tok.low or 0,
				high = tok.high or 0,
				value = tok.value,
				raw = tok.raw,
				parseResult = tok.parseResult or "Ok",
			})
		else
			expr = Factory.node(p, E.Expressions.Number, tok, {
				value = tok.value,
				raw = tok.raw,
				parseResult = tok.parseResult or "Ok",
			})
		end
		if p.storeCstData then
			Cst.setString(p, expr, "sourceString", tok.raw)
		end
	elseif k == T.String then
		p.prev = tok
		p.pos += 1
		expr = Factory.node(p, E.Expressions.String, tok, {
			value = tok.value,
			raw = tok.raw,
			quoteStyle = tok.quoteStyle,
			blockDepth = tok.blockDepth,
		})
		if p.storeCstData then
			Cst.setString(p, expr, "sourceString", tok.raw)
			Cst.setString(p, expr, "quoteStyle", tok.quoteStyle)
			Cst.setNumber(p, expr, "blockDepth", tok.blockDepth)
		end
	elseif k == T.True then
		p.prev = tok
		p.pos += 1
		expr = Factory.node(p, E.Expressions.Bool, tok, { value = true })
	elseif k == T.False then
		p.prev = tok
		p.pos += 1
		expr = Factory.node(p, E.Expressions.Bool, tok, { value = false })
	elseif k == T.Nil then
		p.prev = tok
		p.pos += 1
		expr = Factory.node(p, E.Expressions.Nil, tok, {})
	elseif k == T.DotDotDot then
		p.prev = tok
		p.pos += 1
		expr = Factory.node(p, E.Expressions.Varargs, tok, {})
	elseif k == T.Name then
		p.prev = tok
		p.pos += 1
		local variable = Scopes.resolve(p, tok.value)
		if variable then
			local upvalue = variable.functionDepth ~= nil and variable.functionDepth < p.functionDepth
			expr = Factory.node(p, E.Expressions.Local, tok, {
				name = tok.value,
				variable = variable,
				functionDepth = p.functionDepth,
				loopDepth = p.loopDepth,
				upvalue = upvalue,
			})
			variable.reads += 1
			if upvalue then
				variable.captured = true
			end
			local refs = variable.references
			refs[#refs + 1] = expr
		else
			expr = Factory.node(p, E.Expressions.Global, tok, { name = tok.value })
		end
	elseif k == T.LParen then
		local openTok = tok
		p.prev = tok
		p.pos += 1
		local inner = p.ops.parseExpr(p, 0)
		local closeTok = Cursor.expect(p, T.RParen, "')' to close '('")
		expr = Factory.node(p, E.Expressions.Parentheses, tok, { expression = inner })
		if p.storeCstData then
			Cst.setPosition(p, expr, "openPosition", openTok)
			Cst.setPosition(p, expr, "closePosition", closeTok)
		end
	elseif k == T.LBrace then
		expr = p.ops.parseTable(p)
	elseif k == T.Function then
		p.prev = tok
		p.pos += 1
		expr = p.ops.parseFunctionRest(p, tok, { displayName = nil, isMethod = false })
		expr.kind = E.Expressions.Function
	elseif k == T.If then
		expr = p.ops.parseIfElse(p)
	elseif k == T.InterpSimple then
		p.prev = tok
		p.pos += 1
		local segment = {
			kind = E.StringParts.Text,
			value = tok.value,
			raw = tok.raw,
			location = Factory.tokenLocation(tok),
			startIndex = tok.startIndex,
			endIndex = tok.endIndex,
		}
		expr = Factory.node(p, E.Expressions.InterpolatedString, tok, {
			segments = { segment },
		})
	elseif k == T.InterpBegin then
		expr = p.ops.parseInterpolatedString(p)
	else
		local hooks = p.prefixHooks
		for i = 1, #hooks do
			expr = hooks[i](p)
			if expr then
				break
			end
		end
		if not expr then
			Factory.fail(p, `expected expression, got {Cursor.describe(tok)}`, tok)
		end
	end

	local nextKind = p.tokens[p.pos].kind
	if nextKind == T.Dot
		or nextKind == T.LBracket
		or nextKind == T.Colon
		or nextKind == T.LParen
		or nextKind == T.String
		or nextKind == T.InterpSimple
		or nextKind == T.InterpBegin
		or nextKind == T.LBrace
	then
		return p.ops.parseSuffixes(p, expr)
	end
	return expr
end

return ExpressionPrefix
